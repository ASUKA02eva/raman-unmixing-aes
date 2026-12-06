import tensorflow as tf


# Helper layers
# ========================================================================================================
class _TransformerEncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, nhead, dim_feedforward):
        super(_TransformerEncoderLayer, self).__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(num_heads=nhead, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(dim_feedforward, activation='relu'),
            tf.keras.layers.Dense(d_model)
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization()
        self.layernorm2 = tf.keras.layers.LayerNormalization()
        self.dropout1 = tf.keras.layers.Dropout(0.1)
        self.dropout2 = tf.keras.layers.Dropout(0.1)

    def call(self, x, training):
        attn_output = self.mha(x, x)
        out1 = self.layernorm1(x + self.dropout1(attn_output, training=training))
        ffn_output = self.ffn(out1)
        out2 = self.layernorm2(out1 + self.dropout2(ffn_output, training=training))
        return out2


# Available encoders
# =======================================================================================================
def rectified_tanh(x):
    return tf.keras.activations.relu(tf.keras.activations.tanh(x))


def abs_norm(x):
    return tf.abs(x) / tf.reduce_sum(tf.abs(x), axis=-1, keepdims=True)


def rectified_tanh_norm(x):
    ht = rectified_tanh(x)

    return ht / tf.reduce_sum(ht, axis=-1, keepdims=True)


def soft_rectified_tanh(x, gamma=10.0):
    return (1 / gamma) * tf.math.log(1 + tf.math.exp(gamma * tf.keras.activations.tanh(x)))


class _Encoder(tf.keras.Model):
    def __init__(self, bottleneck_dim, asc, latent_sparsity):
        super(_Encoder, self).__init__()

        activation = 'softmax' if asc else soft_rectified_tanh
        self.bottleneck_layer = tf.keras.layers.Dense(
            bottleneck_dim,
            activation=activation,
            activity_regularizer=tf.keras.regularizers.l1(latent_sparsity) if latent_sparsity > 0.0 else None
        )

    def call(self, x):
        x_hat = self.bottleneck_layer(x)

        return x_hat


class _DenseEncoder(_Encoder):
    def __init__(self, bottleneck_dim, hidden_dims, asc, latent_sparsity):
        super(_DenseEncoder, self).__init__(bottleneck_dim, asc, latent_sparsity)

        self.encoder = tf.keras.models.Sequential()

        if hidden_dims is None:
            hidden_dims = []

        for dim in hidden_dims:
            self.encoder.add(tf.keras.layers.Dense(dim, activation=tf.keras.layers.LeakyReLU(0.02)))

    def call(self, x):
        encoded = self.encoder(x)
        z = super().call(encoded)

        return z


class _ConvolutionalBlock(tf.keras.layers.Layer):
    def __init__(self, kernel_sizes, num_filters):
        super().__init__()
        
        assert len(kernel_sizes) == len(num_filters), "kernel_sizes and num_filters must have the same length"

        self.conv_layers = []
        for kernel_size, num_filter in zip(kernel_sizes, num_filters):
            self.conv_layers.append(
                tf.keras.layers.Conv1D(num_filter, kernel_size=kernel_size, padding='same', activation='relu'))

        self.concat = tf.keras.layers.Concatenate(axis=-1)
        self.linear_dim_reduce = tf.keras.layers.Dense(1)

    def call(self, x):
        intensities = tf.expand_dims(x, axis=-1)

        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_outputs.append(conv_layer(intensities))

        x = self.concat(conv_outputs)
        x = self.linear_dim_reduce(x)
        x = tf.squeeze(x, axis=-1)

        return x


class _ConvolutionalDenseEncoder(_DenseEncoder):
    def __init__(self, bottleneck_dim, kernel_sizes, num_filters, hidden_dims, asc, latent_sparsity):
        assert len(kernel_sizes) == len(num_filters), "kernel_sizes and num_filters must have the same length"

        super(_ConvolutionalDenseEncoder, self).__init__(bottleneck_dim, hidden_dims, asc, latent_sparsity)

        self.conv_block = _ConvolutionalBlock(kernel_sizes, num_filters)

    def call(self, x):
        x = self.conv_block(x)
        z = super().call(x)

        return z


class _TransformerEncoder(_Encoder):
    def __init__(self, bottleneck_dim, d_model, nhead, num_layers, asc, latent_sparsity):
        super(_TransformerEncoder, self).__init__(bottleneck_dim, asc, latent_sparsity)

        self.linear_intensity = tf.keras.layers.Dense(d_model)

        self.transformer_encoder_layers = [_TransformerEncoderLayer(d_model, nhead, d_model * 2) for _ in range(num_layers)]

    def call(self, x, training=True):
        x_transformed = self.linear_intensity(x)

        x_transformed = tf.expand_dims(x_transformed, axis=1)

        for layer in self.transformer_encoder_layers:
            x_transformed = layer(x_transformed, training=training)

        x_encoded = tf.squeeze(x_transformed, axis=1)

        z = super().call(x_encoded)

        return z


class _ConvolutionalTransformerEncoder(_TransformerEncoder):
    def __init__(self, bottleneck_dim, d_model, nhead, num_layers, kernel_sizes, num_filters, asc, latent_sparsity):
        super(_ConvolutionalTransformerEncoder, self).__init__(bottleneck_dim, d_model, nhead, num_layers, asc, latent_sparsity)

        self.conv_block = _ConvolutionalBlock(kernel_sizes, num_filters)

    def call(self, x, training=False):
        x = self.conv_block(x)
        z = super().call(x, training)

        return z

# 新增Available encoders
# =======================================================================================================
class _MambaBlock(tf.keras.layers.Layer):
    """
    简化版1D Mamba块（TensorFlow实现），对应原TransformerEncoderLayer的地位
    保留核心：选择性状态空间 + 门控机制 + 残差连接 + 层归一化
    """
    def __init__(self, d_model, d_state=16, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_state = d_state

        # 输入投影：分裂为 主分支 + 门控分支
        self.in_proj = tf.keras.layers.Dense(2 * d_model, use_bias=False)

        # 选择性状态空间参数
        self.A_log = self.add_weight(
            shape=(d_model, d_state),
            initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.02),
            trainable=True,
            name="A_log"
        )
        self.B_proj = tf.keras.layers.Dense(d_state, use_bias=False)
        self.C_proj = tf.keras.layers.Dense(d_state, use_bias=False)
        self.D = self.add_weight(
            shape=(d_model,),
            initializer="ones",
            trainable=True,
            name="D"
        )

        # 输出投影与正则化
        self.out_proj = tf.keras.layers.Dense(d_model, use_bias=False)
        self.norm = tf.keras.layers.LayerNormalization()
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x, training=False):
        """
        x shape: (batch, seq_len, d_model)
        """
        residual = x
        B, L, D = tf.shape(x)[0], tf.shape(x)[1], self.d_model

        # 1. 输入投影并分裂
        x_proj = self.in_proj(x)
        x_in, gate = tf.split(x_proj, 2, axis=-1)

        # 2. 生成选择性参数
        B_mat = self.B_proj(x_in)  # (B, L, d_state)
        C_mat = self.C_proj(x_in)  # (B, L, d_state)
        A = -tf.exp(self.A_log)    # (d_model, d_state)，保证稳定性

        # 3. 简化状态空间扫描（正式版用并行扫描，此处用逐时间步递推，保证功能正确）
        h = tf.zeros((B, self.d_state), dtype=x_in.dtype)
        outputs = tf.TensorArray(x_in.dtype, size=L)

        for t in tf.range(L):
            x_t = x_in[:, t, :]      # (B, D)
            B_t = B_mat[:, t, :]     # (B, d_state)
            C_t = C_mat[:, t, :]     # (B, d_state)

            # 状态更新：h_t = A * h_{t-1} + B_t * x_t
            h = h * tf.exp(A) + x_t[..., tf.newaxis] * B_t[:, tf.newaxis, :]
            h = tf.reduce_sum(h, axis=1)

            # 输出计算：y_t = C_t * h_t + D * x_t
            y_t = h * C_t + x_t * self.D
            outputs = outputs.write(t, y_t)

        y = outputs.stack()        # (L, B, D)
        y = tf.transpose(y, [1, 0, 2])  # (B, L, D)

        # 4. 门控激活 + 输出投影
        y = y * tf.nn.silu(gate)
        y = self.out_proj(y)
        y = self.dropout(y, training=training)

        # 残差 + 层归一化
        return self.norm(y + residual)

class _MambaEncoder(_Encoder):
    """
    纯Mamba编码器，继承自基类_Encoder
    输入: (batch_size, num_bands) 一维拉曼光谱
    输出: (batch_size, bottleneck_dim) 组分丰度
    """
    def __init__(self, bottleneck_dim, d_model, num_layers, asc, latent_sparsity, d_state=16, dropout=0.1):
        super(_MambaEncoder, self).__init__(bottleneck_dim, asc, latent_sparsity)

        # 输入投影：将单通道光谱映射到高维特征空间
        self.input_proj = tf.keras.layers.Dense(d_model, use_bias=False)

        # 堆叠多层Mamba
        self.mamba_layers = [
            _MambaBlock(d_model, d_state=d_state, dropout=dropout)
            for _ in range(num_layers)
        ]
        self.final_norm = tf.keras.layers.LayerNormalization()

        # 全局池化：将序列特征聚合为单条光谱的全局特征
        self.global_pool = tf.keras.layers.GlobalAveragePooling1D()

    def call(self, x, training=True):
        # x: (B, num_bands) -> 扩充为序列格式 (B, num_bands, 1)
        x = tf.expand_dims(x, axis=-1)

        # 特征投影: (B, L, 1) -> (B, L, d_model)
        x = self.input_proj(x)

        # 经过多层Mamba，完成全谱长程依赖建模
        for layer in self.mamba_layers:
            x = layer(x, training=training)
        x = self.final_norm(x)

        # 全局池化得到全局特征
        x_pooled = self.global_pool(x)

        # 调用基类瓶颈层，输出丰度（自动带ASC/非负约束）
        z = super().call(x_pooled)
        return z

class _ConvolutionalMambaEncoder(_MambaEncoder):
    """
    卷积 + Mamba 编码器，对应原 ConvolutionalTransformerEncoder
    先做多尺度卷积提取局部峰形特征，再用Mamba建模全局长程依赖
    """
    def __init__(self, bottleneck_dim, d_model, num_layers, kernel_sizes, num_filters, asc, latent_sparsity, d_state=16, dropout=0.1):
        super(_ConvolutionalMambaEncoder, self).__init__(
            bottleneck_dim, d_model, num_layers, asc, latent_sparsity, d_state, dropout
        )
        # 复用原代码的卷积块
        self.conv_block = _ConvolutionalBlock(kernel_sizes, num_filters)

    def call(self, x, training=False):
        # 先过卷积块提取局部特征
        x = self.conv_block(x)
        # 再过Mamba全局建模
        z = super().call(x, training)
        return z


class _DilatedConvBlock(tf.keras.layers.Layer):
    """
    多尺度膨胀1D卷积块
    并行多路相同核大小、不同膨胀率的卷积，在不增加参数量的前提下扩大感受野
    输入输出格式与原_ConvolutionalBlock完全一致
    """
    def __init__(self, dilation_rates, num_filters, kernel_size=3):
        super().__init__()
        
        assert len(dilation_rates) == len(num_filters), "dilation_rates and num_filters must have the same length"

        self.conv_layers = []
        for dilation, num_filter in zip(dilation_rates, num_filters):
            self.conv_layers.append(
                tf.keras.layers.Conv1D(
                    num_filter, 
                    kernel_size=kernel_size, 
                    padding='same', 
                    dilation_rate=dilation,
                    activation='relu'
                )
            )

        self.concat = tf.keras.layers.Concatenate(axis=-1)
        self.linear_dim_reduce = tf.keras.layers.Dense(1)

    def call(self, x):
        intensities = tf.expand_dims(x, axis=-1)

        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_outputs.append(conv_layer(intensities))

        x = self.concat(conv_outputs)
        x = self.linear_dim_reduce(x)
        x = tf.squeeze(x, axis=-1)

        return x


class _DilatedConvDenseEncoder(_DenseEncoder):
    """
    膨胀卷积 + 全连接编码器
    对应原 _ConvolutionalDenseEncoder，替换普通卷积为多尺度膨胀卷积
    """
    def __init__(self, bottleneck_dim, dilation_rates, num_filters, hidden_dims, asc, latent_sparsity, kernel_size=3):
        assert len(dilation_rates) == len(num_filters), "dilation_rates and num_filters must have the same length"

        super(_DilatedConvDenseEncoder, self).__init__(bottleneck_dim, hidden_dims, asc, latent_sparsity)

        self.conv_block = _DilatedConvBlock(dilation_rates, num_filters, kernel_size)

    def call(self, x):
        x = self.conv_block(x)
        z = super().call(x)
        return z

class _ECA1DBlock(tf.keras.layers.Layer):
    """
    1D 高效通道注意力（ECA-Net）
    无降维、轻量级，仅通过一维卷积完成通道间信息交互
    输入: (batch, seq_len, channels)
    输出: 同shape，通道加权后结果
    """
    def __init__(self, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.avg_pool = tf.keras.layers.GlobalAveragePooling1D()
        self.conv = tf.keras.layers.Conv1D(
            filters=1,
            kernel_size=kernel_size,
            padding='same',
            use_bias=False
        )
        self.sigmoid = tf.keras.layers.Activation('sigmoid')

    def call(self, x):
        # x shape: (B, L, C)
        # 全局平均池化得到通道统计量: (B, C) -> (B, 1, C)
        y = self.avg_pool(x)
        y = tf.expand_dims(y, axis=1)

        # 1D卷积做通道间交互
        y = self.conv(y)
        y = self.sigmoid(y)  # 得到每个通道的权重 (B, 1, C)

        # 逐通道加权
        return x * y


class _DilatedConvECAEncoder(_DilatedConvDenseEncoder):
    """
    膨胀卷积 + ECA通道注意力 + 全连接编码器
    在原膨胀卷积编码器基础上插入通道注意力，强化特征筛选能力
    """
    def __init__(self, bottleneck_dim, dilation_rates, num_filters, hidden_dims, asc, latent_sparsity,
                 kernel_size=3, eca_kernel_size=3):
        super().__init__(
            bottleneck_dim, dilation_rates, num_filters, hidden_dims, asc, latent_sparsity, kernel_size
        )
        # 在卷积块之后、全连接之前插入ECA注意力
        self.eca = _ECA1DBlock(kernel_size=eca_kernel_size)

    def call(self, x):
        intensities = tf.expand_dims(x, axis=-1)

        # 多尺度膨胀卷积提取特征
        conv_outputs = []
        for conv_layer in self.conv_block.conv_layers:
            conv_outputs.append(conv_layer(intensities))
        x = self.conv_block.concat(conv_outputs)

        # 新增：通道注意力加权
        x = self.eca(x)

        # 降维 + 后续全连接 + 瓶颈层
        x = self.conv_block.linear_dim_reduce(x)
        x = tf.squeeze(x, axis=-1)

        z = super(_DilatedConvDenseEncoder, self).call(x)
        return z












# Available decoders
# =======================================================================================================
class _Decoder(tf.keras.Model):
    def _get_endmembers(self):
        # get input dimension of first layer
        bottleneck_dim = self.trainable_weights[0].shape[0]
        one_hot_latent_vectors = tf.eye(bottleneck_dim)

        endmembers = self.call(one_hot_latent_vectors)

        return endmembers.numpy()


class _LinearUnmixingDecoder(_Decoder):
    def __init__(self, output_dim, use_bias):
        _Decoder.__init__(self)

        self.linear_layer = tf.keras.layers.Dense(
            output_dim, activation='linear', kernel_constraint=tf.keras.constraints.NonNeg(), use_bias=use_bias)

    def call(self, x):
        x = self.linear_layer(x)

        return x

    def _get_endmembers(self):
        return self.linear_layer.trainable_variables[0].numpy()


class _FanBiLinearUnmixingDecoder(_LinearUnmixingDecoder):
    def __init__(self, output_dim, use_bias):
        _LinearUnmixingDecoder.__init__(self, output_dim, use_bias)

    def call(self, x):
        linear_part = self.linear_layer(x)

        # Bilinear part
        bottleneck_dim = self.linear_layer.weights[0]

        bottleneck_dim_multiplied = x[..., :, None] * bottleneck_dim[:, ...]

        bilinear_terms = tf.math.multiply(tf.expand_dims(bottleneck_dim_multiplied, 1), tf.expand_dims(bottleneck_dim_multiplied, 2))

        shape = tf.shape(bilinear_terms)
        i, j = tf.meshgrid(tf.range(shape[1]), tf.range(shape[2]), indexing='ij')
        mask = (i - j) > 1

        mask = tf.expand_dims(tf.expand_dims(mask, 0), -1)

        upper_triangular = bilinear_terms * tf.dtypes.cast(mask, bilinear_terms.dtype)

        bilinear_part = tf.reduce_sum(upper_triangular, [1, 2])

        return linear_part + bilinear_part

    def _get_endmembers(self):
        return _Decoder._get_endmembers(self)


class _PPNMUnmixingDecoder(_LinearUnmixingDecoder):
    def __init__(self, output_dim, use_bias):
        _LinearUnmixingDecoder.__init__(self, output_dim, use_bias)
        self.b = tf.Variable(0.0, trainable=True)

    def call(self, x):
        linear_part = self.linear_layer(x)

        # Bilinear part
        bilinear_part = self.b + linear_part ** 2

        return linear_part + bilinear_part


class _GeneralUnmixingDecoder(_Decoder):
    def __init__(self, output_dim, hidden_dims):
        _Decoder.__init__(self)

        self.decoder = tf.keras.models.Sequential()

        if hidden_dims is None:
            hidden_dims = []
        for dim in hidden_dims:
            self.decoder.add(tf.keras.layers.Dense(dim, activation=tf.keras.layers.LeakyReLU(0.02)))

        self.decoder.add(tf.keras.layers.Dense(output_dim, activation=tf.keras.layers.LeakyReLU(0.02), kernel_constraint=tf.keras.constraints.NonNeg()))

    def call(self, x):
        x = self.decoder(x)
        return x


class _PostnonlinearUnmixingDecoder(_LinearUnmixingDecoder, _GeneralUnmixingDecoder):
    def __init__(self, output_dim, use_bias, hidden_dims):
        _LinearUnmixingDecoder.__init__(self, output_dim, use_bias)
        _GeneralUnmixingDecoder.__init__(self, output_dim, hidden_dims)

    def call(self, x):
        x_linear = super().call(x)
        x_postnonlinear = self.decoder(x_linear)
        return x_postnonlinear

    def _get_endmembers(self):
        return _Decoder._get_endmembers(self)


class _AdditivePostnonlinearUnmixingDecoder(_PostnonlinearUnmixingDecoder):
    def call(self, x):
        x_linear = self.linear_layer(x)
        x_postnonlinear = self.decoder(x_linear)
        x_hat = tf.keras.layers.Add()([x_linear, x_postnonlinear])

        return x_hat

    def _get_endmembers(self):
        return _Decoder._get_endmembers(self)


# Factory method for creating decoders
# ------------------------------------
def get_decoder(decoder_type, output_dim, *, use_bias, hidden_dims):
    if decoder_type == 'linear':
        return _LinearUnmixingDecoder(output_dim, use_bias)
    elif decoder_type == 'postnonlinear':
        return _PostnonlinearUnmixingDecoder(output_dim, use_bias, hidden_dims)
    elif decoder_type == 'additivepostnonlinear':
        return _AdditivePostnonlinearUnmixingDecoder(output_dim, use_bias, hidden_dims)
    elif decoder_type == 'fanbilinear':
        return _FanBiLinearUnmixingDecoder(output_dim, use_bias)
    elif decoder_type == 'ppnm':
        return _PPNMUnmixingDecoder(output_dim, use_bias)
    elif decoder_type == 'general':
        return _GeneralUnmixingDecoder(output_dim, hidden_dims)
    else:
        raise ValueError(f'Unknown decoder type: {decoder_type}')


# Available autoencoders
# =======================================================================================================
class _UnmixingAE(tf.keras.Model):
    def __init__(self, encoder, decoder):
        super(_UnmixingAE, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

    def call(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)

        return x_hat

    def get_abundances(self, data):
        return self.encoder(data)

    def get_endmembers(self):
        return self.decoder._get_endmembers()


# Autoencoders
# ------------
class DenseAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, encoder_hidden_dims=None, decoder_hidden_dims=None, use_bias=False, asc=True, latent_sparsity=0.0):
        encoder = _DenseEncoder(bottleneck_dim, encoder_hidden_dims, asc, latent_sparsity)
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(DenseAE, self).__init__(encoder, decoder)


class ConvolutionalAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, kernel_sizes, num_filters, encoder_hidden_dims=None, decoder_hidden_dims=None, use_bias=False, asc=True, latent_sparsity=0.0):
        encoder = _ConvolutionalDenseEncoder(bottleneck_dim, kernel_sizes, num_filters, encoder_hidden_dims, asc, latent_sparsity)
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(ConvolutionalAE, self).__init__(encoder, decoder)


class TransformerAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, d_model, num_heads, num_layers, decoder_hidden_dims=None, use_bias=False, asc=True, latent_sparsity=0.0):
        encoder = _TransformerEncoder(bottleneck_dim, d_model, num_heads, num_layers, asc, latent_sparsity)
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(TransformerAE, self).__init__(encoder, decoder)


class ConvolutionalTransformerAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, d_model, num_heads, num_layers, kernel_sizes, num_filters, decoder_hidden_dims=None, use_bias=False, asc=True, latent_sparsity=0.0):
        encoder = _ConvolutionalTransformerEncoder(bottleneck_dim, d_model, num_heads, num_layers, kernel_sizes, num_filters, asc, latent_sparsity)
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(ConvolutionalTransformerAE, self).__init__(encoder, decoder)

# 新增Autoencoders
# =======================================================================================================
class MambaAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, d_model=64, num_layers=2, d_state=16,
                 decoder_hidden_dims=None, use_bias=False, asc=True, latent_sparsity=0.0, dropout=0.1):
        encoder = _MambaEncoder(
            bottleneck_dim, d_model, num_layers, asc, latent_sparsity,
            d_state=d_state, dropout=dropout
        )
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)
        super(MambaAE, self).__init__(encoder, decoder)

class ConvolutionalMambaAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, d_model=64, num_layers=2, d_state=16,
                 kernel_sizes, num_filters, decoder_hidden_dims=None, use_bias=False, asc=True,
                 latent_sparsity=0.0, dropout=0.1):
        encoder = _ConvolutionalMambaEncoder(
            bottleneck_dim, d_model, num_layers, kernel_sizes, num_filters, asc, latent_sparsity,
            d_state=d_state, dropout=dropout
        )
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)
        super(ConvolutionalMambaAE, self).__init__(encoder, decoder)

class DilatedConvAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, dilation_rates=None, num_filters=None, 
                 kernel_size=3, encoder_hidden_dims=None, decoder_hidden_dims=None, 
                 use_bias=False, asc=True, latent_sparsity=0.0):
        # 默认配置：3路膨胀，感受野分别为3/7/15
        if dilation_rates is None:
            dilation_rates = [1, 2, 4]
        if num_filters is None:
            num_filters = [16, 16, 16]

        encoder = _DilatedConvDenseEncoder(
            bottleneck_dim, dilation_rates, num_filters, encoder_hidden_dims, 
            asc, latent_sparsity, kernel_size
        )
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(DilatedConvAE, self).__init__(encoder, decoder)

class DilatedConvECAAE(_UnmixingAE):
    def __init__(self, input_dim, bottleneck_dim, decoder_type, *, dilation_rates=None, num_filters=None,
                 kernel_size=3, eca_kernel_size=3, encoder_hidden_dims=None, decoder_hidden_dims=None,
                 use_bias=False, asc=True, latent_sparsity=0.0):
        if dilation_rates is None:
            dilation_rates = [1, 2, 4]
        if num_filters is None:
            num_filters = [16, 16, 16]

        encoder = _DilatedConvECAEncoder(
            bottleneck_dim, dilation_rates, num_filters, encoder_hidden_dims,
            asc, latent_sparsity, kernel_size, eca_kernel_size
        )
        decoder = get_decoder(decoder_type, input_dim, use_bias=use_bias, hidden_dims=decoder_hidden_dims)

        super(DilatedConvECAAE, self).__init__(encoder, decoder)


# Available training losses
# =======================================================================================================
cos = tf.losses.CosineSimilarity()
mse = tf.losses.MeanSquaredError()


def SAD(x, y):
    return tf.math.acos(-1*cos(x, y))


def PCC(y_true, y_pred):
    # Compute means
    mean_y_true = tf.reduce_mean(y_true, axis=-1, keepdims=True)
    mean_y_pred = tf.reduce_mean(y_pred, axis=-1, keepdims=True)

    # Compute Pearson’s Correlation Coefficient (r)
    numerator = tf.reduce_sum((y_true - mean_y_true) * (y_pred - mean_y_pred), axis=-1)
    denominator = tf.sqrt(tf.reduce_sum(tf.square(y_true - mean_y_true), axis=-1) *
                          tf.reduce_sum(tf.square(y_pred - mean_y_pred), axis=-1))

    # Ensure denominator isn't zero
    denominator = tf.where(denominator == 0, 1e-10, denominator)

    r = numerator / denominator

    # Convert to loss.
    return 1 - r


def MSE_SAD(beta=1.0):
    def loss(y_true, y_pred):
        return beta * mse(y_true, y_pred) + SAD(y_true, y_pred)
    return loss
