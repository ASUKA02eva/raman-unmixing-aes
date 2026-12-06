import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import ramanspy as rp
from pathlib import Path

import unmix
import autoencoders


def _prepare_data(dataset_folder, *, normalize=False, preprocess=False):
    """
    完全复刻 experiment._experiment() 的数据加载和预处理逻辑。
    """
    gt_endmembers, gt_abundances, mixed_image, spectral_axis = \
        unmix.load_data(dataset_folder)

    rp_mixed_image = rp.SpectralImage(mixed_image, spectral_axis)

    # 注意：顺序必须和 experiment._experiment() 一致
    if normalize:
        normalizer = rp.preprocessing.normalise.Vector(pixelwise=False)
        rp_mixed_image, gt_endmembers = normalizer.apply([
            rp_mixed_image,
            rp.SpectralImage(gt_endmembers, spectral_axis),
        ])
        gt_endmembers = gt_endmembers.spectral_data

    if preprocess:
        preprocesser = rp.preprocessing.Pipeline([
            rp.preprocessing.misc.Cropper(region=(400, 1800)),
            rp.preprocessing.baseline.ASPLS(),
            rp.preprocessing.normalise.Vector(pixelwise=False),
        ])
        rp_mixed_image, gt_endmembers = preprocesser.apply([
            rp_mixed_image,
            rp.SpectralImage(gt_endmembers, spectral_axis),
        ])
        gt_endmembers = gt_endmembers.spectral_data

    return rp_mixed_image, gt_endmembers, gt_abundances


def train_save(
    model_factory,
    dataset_folder,
    out_dir,
    *,
    num_endmembers,
    epochs=10,
    batch_size=32,
    learning_rate=1e-3,
    ae_loss=None,
    normalize=False,
    preprocess=False,
    seed=42,
    model_config=None,
    save_optimizer=True,
    save_every_epoch=False,
    save_saved_model=False,
    checkpoint_path=None,
    load_best=False,
    verbose=2,
):
    """
    在指定数据集上训练一个指定模型，并保存权重、配置、训练历史和指标。

    Parameters
    ----------
    model_factory : callable
        callable(input_dim, num_endmembers) -> model
    dataset_folder : str
        包含 gt_endmembers.pkl / gt_abundance_image.pkl / spectral_axis.pkl
        和混合图像 pkl 的数据集文件夹。
    out_dir : str
        结果保存目录。
    num_endmembers : int
        端元数。
    epochs, batch_size, learning_rate : int/float
        训练参数。
    ae_loss : callable, optional
        自编码器损失，默认 autoencoders.SAD。
    normalize, preprocess : bool
        是否执行与 experiment._experiment() 相同的归一化/预处理。
    seed : int
        随机种子。
    model_config : dict, optional
        模型构造参数。若不传，且 model_factory 带有 model_config 属性
        （make_factory 会自动设置），则使用 factory 的默认配置。
    save_optimizer : bool
        是否保存优化器状态。
    save_every_epoch : bool
        是否每个 epoch 保存一次权重。
    save_saved_model : bool
        是否额外导出 SavedModel（推理用）。
    checkpoint_path : str, optional
        最优权重保存路径（文件路径，例如 out_dir/best.weights.h5）。
    load_best : bool
        训练结束后是否加载 checkpoint_path 的最优权重。
        注意：开启后保存的 model.weights.h5 和指标对应 best epoch，
        与 experiment.run() 的最终 epoch 口径不同。
    verbose : int
        Keras 训练日志级别。
    """

    os.makedirs(out_dir, exist_ok=True)

    # 重要：先设种子，再加载/预处理/构造模型
    # 这样和 experiment.run() 的顺序一致
    unmix.set_seeds(int(seed))

    rp_mixed_image, gt_endmembers, gt_abundances = _prepare_data(
        dataset_folder,
        normalize=normalize,
        preprocess=preprocess,
    )

    if isinstance(rp_mixed_image, list):
        raise ValueError(
            "train_save 目前一次只支持一个混合图像；"
            "请确保 dataset_folder 中只有一个混合图像 pkl。"
        )

    input_dim = len(rp_mixed_image.spectral_axis)

    # 如果调用方没有显式传 config，尝试使用 factory 自带的 config。
    # make_factory() 会把默认结构参数挂到 factory.model_config 上。
    if model_config is None:
        model_config = getattr(model_factory, "model_config", None)

    # 方案 A：config 中的 input_dim 必须和预处理后的实际维度一致
    if model_config is not None:
        model_config = dict(model_config)
        model_config["input_dim"] = int(input_dim)
        if model_config.get("bottleneck_dim") is None:
            model_config["bottleneck_dim"] = int(num_endmembers)

    model = model_factory(input_dim, num_endmembers)

    history = None
    is_ae = isinstance(model, autoencoders._UnmixingAE)

    # ------------------------------------------------------------
    # 1. 自编码器：自己训练，才能拿到 history、batch_size、lr
    # ------------------------------------------------------------
    if is_ae:
        spectra = [rp_mixed_image]

        spectral_data_concat = np.concatenate([
            scan.flat.spectral_data for scan in spectra
        ])

        # 和 unmix._ae_unmixing 保持一致
        np.random.shuffle(spectral_data_concat)

        model.compile(
            optimizer=tf.optimizers.legacy.Adam(learning_rate=learning_rate),
            loss=ae_loss if ae_loss is not None else autoencoders.SAD,
        )

        callbacks = []

        if save_every_epoch:
            epoch_dir = os.path.join(out_dir, "epochs")
            os.makedirs(epoch_dir, exist_ok=True)
            callbacks.append(tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(epoch_dir, "epoch_{epoch:02d}.weights.h5"),
                save_weights_only=True,
                save_best_only=False,
            ))

        if checkpoint_path is not None:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            callbacks.append(tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="loss",
                save_best_only=True,
                save_weights_only=True,
                verbose=verbose,
            ))

        history = model.fit(
            spectral_data_concat,
            spectral_data_concat,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=callbacks,
        )

        # 保存优化器状态（对应最终训练状态）。
        # 如果后面 load_best=True，model.weights.h5 会被替换为 best 权重，
        # 但这里的优化器状态仍然对应 final epoch，适合“继续训练”而不是“从 best 继续”。
        if save_optimizer:
            ckpt_dir = os.path.join(out_dir, "checkpoint")
            os.makedirs(ckpt_dir, exist_ok=True)
            checkpoint = tf.train.Checkpoint(
                model=model,
                optimizer=model.optimizer,
            )
            checkpoint.save(os.path.join(ckpt_dir, "ckpt"))

        # 可选：加载最优权重
        if checkpoint_path is not None and load_best:
            if os.path.exists(checkpoint_path):
                # 保留最终权重，方便区分 best 和 final
                model.save_weights(
                    os.path.join(out_dir, "model.final.weights.h5")
                )
                model.load_weights(checkpoint_path)
                if verbose:
                    print(f"Loaded best weights from: {checkpoint_path}")
            else:
                print(
                    f"Warning: checkpoint not found: {checkpoint_path}; "
                    "using final weights."
                )

        endmembers = model.get_endmembers()

        abundance_list = [
            model.get_abundances(scan.flat.spectral_data).numpy().reshape(
                list(scan.shape) + [-1]
            )
            for scan in spectra
        ]
        abundance_list = [np.moveaxis(a, -1, 0) for a in abundance_list]

        abundances = abundance_list[0]

        # 保存权重
        model.save_weights(os.path.join(out_dir, "model.weights.h5"))

        # 保存 history
        if history is not None:
            history_dict = {
                k: [float(x) for x in values]
                for k, values in history.history.items()
            }
            with open(os.path.join(out_dir, "history.json"), "w",
                      encoding="utf-8") as f:
                json.dump(history_dict, f, indent=2, ensure_ascii=False)

            pd.DataFrame(history.history).to_csv(
                os.path.join(out_dir, "history.csv"),
                index_label="epoch",
            )

        # 可选：导出 SavedModel（推理用）
        if save_saved_model:
            class ExportModule(tf.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                @tf.function(input_signature=[
                    tf.TensorSpec([None, input_dim], tf.float32)
                ])
                def abundances(self, x):
                    return self.model.get_abundances(x)

                @tf.function(input_signature=[
                    tf.TensorSpec([None, input_dim], tf.float32)
                ])
                def reconstruct(self, x):
                    return self.model(x)

            export = ExportModule(model)
            tf.saved_model.save(
                export,
                os.path.join(out_dir, "saved_model"),
                signatures={
                    "abundances": export.abundances,
                    "reconstruct": export.reconstruct,
                },
            )

    # ------------------------------------------------------------
    # 2. 传统方法：PCA / N-FINDR / VCA，没有权重
    # ------------------------------------------------------------
    else:
        endmembers, abundances = unmix.unmixing(model, rp_mixed_image)

        # ramanspy 的 PCA / VCA / NFINDR 返回的是 endmember 列表，
        # 转成 (K, L) ndarray 后再交给 unmix.evaluate()。
        endmembers = np.asarray(endmembers)
        if isinstance(abundances, list):
            abundances = np.asarray(abundances)

    # ------------------------------------------------------------
    # 3. 保存端元、丰度
    # ------------------------------------------------------------
    np.save(
        os.path.join(out_dir, "endmembers.npy"),
        np.asarray(endmembers),
    )

    if isinstance(abundances, list):
        for i, abundance in enumerate(abundances):
            np.save(
                os.path.join(out_dir, f"abundances_{i}.npy"),
                np.asarray(abundance),
            )
    else:
        np.save(
            os.path.join(out_dir, "abundances.npy"),
            np.asarray(abundances),
        )

    # ------------------------------------------------------------
    # 4. 保存指标
    # ------------------------------------------------------------
    if gt_endmembers is not None and gt_abundances is not None:
        mse, sad, pcc, ordered_e, ordered_a = unmix.evaluate(
            endmembers,
            abundances,
            gt_endmembers,
            gt_abundances,
        )

        pd.DataFrame([{
            "SAD": sad,
            "PCC": pcc,   # 实际是 1 - Pearson r
            "MSE": mse,
        }]).to_csv(
            os.path.join(out_dir, "metrics.csv"),
            index=False,
        )

    # ------------------------------------------------------------
    # 5. 保存配置和参数
    # ------------------------------------------------------------
    if model_config is not None:
        with open(os.path.join(out_dir, "model_config.json"), "w",
                  encoding="utf-8") as f:
            json.dump(model_config, f, indent=2, ensure_ascii=False)

    loss_name = (
        getattr(ae_loss, "__name__", str(ae_loss))
        if ae_loss is not None
        else autoencoders.SAD.__name__
    )

    params = {
        "dataset_folder": str(dataset_folder),
        "input_dim": int(input_dim),
        "num_endmembers": int(num_endmembers),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "ae_loss": loss_name,
        "normalize": bool(normalize),
        "preprocess": bool(preprocess),
        "seed": int(seed),
        "is_autoencoder": bool(is_ae),
        "save_optimizer": bool(save_optimizer),
        "save_every_epoch": bool(save_every_epoch),
        "save_saved_model": bool(save_saved_model),
        "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
        "load_best": bool(load_best),
        "model_config": model_config,
    }

    if model_config is not None:
        params["model_class"] = model_config.get("model_class")
        params["decoder_type"] = model_config.get("decoder_type")
        params["asc"] = model_config.get("asc")

    with open(os.path.join(out_dir, "params.json"), "w",
              encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print("saved to:", out_dir)

    return endmembers, abundances, history, model


def make_factory(name, decoder_type="linear", asc=True,
                 include_conventional=False):
    """
    基于 unmix.init_models() 构造指定模型。

    这样构造顺序和 experiment._experiment() 一致，便于指标对比。
    factory.model_config 会自动记录 init_models() 中对应模型的默认结构，
    train_save() 在 model_config=None 时会使用它。
    """
    base_config = {
        "input_dim": None,
        "bottleneck_dim": None,   # 运行时填入 num_endmembers
        "decoder_type": decoder_type,
        "use_bias": False,
        "asc": asc,
        "latent_sparsity": 0.0,
    }

    if name == "Dense AE":
        model_config = {
            "model_class": "DenseAE",
            "encoder_hidden_dims": [128],
            "decoder_hidden_dims": None,
            **base_config,
        }
    elif name == "Convolutional AE":
        model_config = {
            "model_class": "ConvolutionalAE",
            "kernel_sizes": [3, 5],
            "num_filters": [16, 16],
            "encoder_hidden_dims": [128],
            "decoder_hidden_dims": None,
            **base_config,
        }
    elif name == "Transformer AE":
        model_config = {
            "model_class": "TransformerAE",
            "d_model": 32,
            "num_heads": 2,
            "num_layers": 1,
            "decoder_hidden_dims": None,
            **base_config,
        }
    elif name == "Convolutional Transformer AE":
        model_config = {
            "model_class": "ConvolutionalTransformerAE",
            "d_model": 32,
            "num_heads": 2,
            "num_layers": 1,
            "kernel_sizes": [3, 5],
            "num_filters": [16, 16],
            "decoder_hidden_dims": None,
            **base_config,
        }
    else:
        # 传统方法（PCA / VCA / N-FINDR）没有权重和可重建 config，
        # 但仍然保留一个描述性 config，便于记录。
        model_config = {
            "model_class": name,
            "input_dim": None,
            "bottleneck_dim": None,
            "decoder_type": decoder_type,
            "asc": asc,
        }

    def factory(input_dim, num_endmembers):
        methods = dict(unmix.init_models(
            spectral_size=input_dim,
            num_endmembers=num_endmembers,
            decoder_type=decoder_type,
            include_conventional=include_conventional,
            asc=asc,
        ))

        if name not in methods:
            available = ", ".join(methods.keys())
            raise ValueError(
                f"Unknown model name: {name}. Available: {available}"
            )

        return methods[name]

    factory.model_config = model_config
    return factory


def build_model_from_config(config, model_registry=None):
    """
    根据 model_config.json 重建模型结构。

    默认支持项目里的四个 AE；如果你有 MambaAE 等自定义模型，
    可以通过 model_registry 传入：
        build_model_from_config(config, {"MambaAE": MambaAE})
    """
    cfg = dict(config)
    model_class = cfg.pop("model_class", None)

    registry = {
        "DenseAE": autoencoders.DenseAE,
        "ConvolutionalAE": autoencoders.ConvolutionalAE,
        "TransformerAE": autoencoders.TransformerAE,
        "ConvolutionalTransformerAE": autoencoders.ConvolutionalTransformerAE,
    }

    if model_registry:
        registry.update(model_registry)

    if model_class not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(
            f"Unknown model_class: {model_class}. Available: {available}"
        )

    return registry[model_class](**cfg)


def load_saved_model(out_dir, model_registry=None):
    """
    加载 train_save 保存的模型（方案 A：weights + config）。

    Returns
    -------
    model, config
    """
    config_path = os.path.join(out_dir, "model_config.json")
    weights_path = os.path.join(out_dir, "model.weights.h5")

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"model_config.json not found in {out_dir}. "
            "保存时请传入 model_config，或使用 make_factory 自动生成配置。"
        )
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"model.weights.h5 not found in {out_dir}."
        )

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    model = build_model_from_config(config, model_registry=model_registry)

    # 先 build，再加载权重
    _ = model(tf.zeros((1, config["input_dim"]), dtype=tf.float32))
    model.load_weights(weights_path)

    return model, config


def restore_training_checkpoint(
    model,
    checkpoint_dir,
    *,
    input_dim=None,
    learning_rate=1e-3,
    loss=None,
):
    """
    恢复优化器状态，便于继续训练。

    注意：TensorFlow checkpoint 只保存变量，不保存结构；
    需要先按 model_config.json 重建模型。
    """
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(
            f"No checkpoint found in {checkpoint_dir}."
        )

    if input_dim is not None:
        _ = model(tf.zeros((1, input_dim), dtype=tf.float32))

    model.compile(
        optimizer=tf.optimizers.legacy.Adam(learning_rate=learning_rate),
        loss=loss if loss is not None else autoencoders.SAD,
    )

    checkpoint = tf.train.Checkpoint(
        model=model,
        optimizer=model.optimizer,
    )
    status = checkpoint.read(latest)
    status.expect_partial()

    return model


def run_replicates(
    model_factory,
    dataset_folder,
    root_out_dir,
    *,
    num_endmembers,
    replicates=5,
    experiment_seed=42,
    **kwargs,
):
    """
    复刻 experiment.run() 的多重复训练方式：
        np.random.seed(experiment_seed)
        seeds = np.random.randint(0, 10000, replicates)

    对每个 seed 调用 train_save，最后汇总 mean/std。
    """
    if "seed" in kwargs:
        raise TypeError(
            "run_replicates 自己生成 seed，不要通过 kwargs 传 seed。"
        )

    os.makedirs(root_out_dir, exist_ok=True)

    np.random.seed(experiment_seed)
    seeds = np.random.randint(0, 10000, replicates)

    all_metrics = []

    for i, seed in enumerate(seeds):
        out_dir = os.path.join(root_out_dir, f"replicate_{i + 1}")

        replicate_kwargs = dict(kwargs)

        # 如果调用方给了 checkpoint_path，每个 replicate 使用自己的文件，
        # 避免多个重复实验互相覆盖。
        if replicate_kwargs.get("checkpoint_path") is not None:
            replicate_kwargs["checkpoint_path"] = os.path.join(
                out_dir, "best.weights.h5"
            )

        train_save(
            model_factory,
            dataset_folder=dataset_folder,
            out_dir=out_dir,
            num_endmembers=num_endmembers,
            seed=int(seed),
            **replicate_kwargs,
        )

        metrics_path = os.path.join(out_dir, "metrics.csv")
        if os.path.exists(metrics_path):
            metrics = pd.read_csv(metrics_path)
            metrics.insert(0, "replicate", i + 1)
            metrics.insert(1, "seed", int(seed))
            all_metrics.append(metrics)

    if not all_metrics:
        print("No metrics.csv found; check that GT files are available.")
        return None

    metrics_all = pd.concat(all_metrics, ignore_index=True)
    metrics_all.to_csv(
        os.path.join(root_out_dir, "metrics_all.csv"),
        index=False,
    )

    # experiment.run() 用的是 np.std（ddof=0），这里保持一致。
    summary = pd.DataFrame([{
        "SAD_mean": metrics_all["SAD"].mean(),
        "SAD_std": metrics_all["SAD"].std(ddof=0),
        "PCC_mean": metrics_all["PCC"].mean(),
        "PCC_std": metrics_all["PCC"].std(ddof=0),
        "MSE_mean": metrics_all["MSE"].mean(),
        "MSE_std": metrics_all["MSE"].std(ddof=0),
    }])

    summary.to_csv(
        os.path.join(root_out_dir, "metrics_summary.csv"),
        index=False,
    )

    return summary
