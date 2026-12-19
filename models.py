from __future__ import annotations




def build_model(variant, cfg):
    import tensorflow as tf
    L = tf.keras.layers
    if variant == 'cnn_envelope':
        inp = tf.keras.Input((cfg.window, cfg.channels), name='envelope_window')
        x = inp
        for filters in (64, 128, 128):
            x = L.Conv1D(filters, 5, padding='same')(x)
            x = L.BatchNormalization()(x)
            x = L.ReLU()(x)
            x = L.MaxPool1D(2)(x)
            x = L.Dropout(cfg.dropout)(x)
        x = L.GlobalAveragePooling1D()(x)
        x = L.Dense(128, activation='relu')(x)
        x = L.Dropout(.4)(x)
        out = L.Dense(cfg.classes, activation='softmax')(x)
        model = tf.keras.Model({'envelope_window': inp}, out, name='cnn_envelope')
    else:
        # Filtro solo lungo frequenza; nessun pooling fra elettrodi.
        n_freq = cfg.stft_window // 2 + 1
        frame = tf.keras.Input((n_freq, cfg.channels, 1))
        z = L.Conv2D(8, (5, 1), padding='same', activation='relu')(frame)
        z = L.MaxPool2D((2, 1))(z)
        z = L.Conv2D(16, (3, 1), padding='same', activation='relu')(z)
        z = L.MaxPool2D((2, 1))(z)
        z = L.AveragePooling2D((max(1, n_freq // 8), 1))(z)
        z = L.Flatten()(z)
        width = max(1, n_freq // 3)
        bands = L.AveragePooling2D((width, 1), strides=(width, 1))(frame)
        bands = L.Flatten()(bands)
        z = L.Concatenate()([z, bands])
        z = L.Dense(64, activation='relu')(z)
        z = L.Dropout(cfg.dropout)(z)
        encoder = tf.keras.Model(frame, z, name='spectral_encoder')
        spec = tf.keras.Input((None, n_freq, cfg.channels, 1), name='stft_sequence')
        x = L.TimeDistributed(encoder, name='spectral_frames')(spec)
        inputs = {'stft_sequence': spec}
        if variant == 'fusion':
            env = tf.keras.Input((None, cfg.channels), name='envelope_sequence')
            # Mantiene la stessa griglia temporale del ramo spettrale.
            amplitude = L.Conv1D(32, 5, padding='causal', name='env_conv1')(env)
            amplitude = L.LayerNormalization(axis=-1, name='env_norm1')(amplitude)
            amplitude = L.ReLU(name='env_relu1')(amplitude)
            amplitude = L.Dropout(cfg.dropout, name='env_dropout1')(amplitude)

            amplitude = L.Conv1D(64, 5, padding='causal', name='env_conv2')(amplitude)
            amplitude = L.LayerNormalization(axis=-1, name='env_norm2')(amplitude)
            amplitude = L.ReLU(name='env_relu2')(amplitude)
            amplitude = L.Dropout(cfg.dropout, name='envelope_embedding')(amplitude)
            x = L.Concatenate(name='spectral_envelope_fusion')([x, amplitude])
            x = L.Dense(64, activation='relu', name='frame_embedding')(x)
            inputs['envelope_sequence'] = env
        x = L.LSTM(cfg.lstm_units, return_sequences=True, name='temporal_memory')(x)
        x = L.Dropout(cfg.dropout)(x)
        out = L.Dense(cfg.classes, activation='softmax', name='class_probabilities')(x)
        model = tf.keras.Model(inputs, out, name=variant)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg.lr, clipnorm=1.0),
                  loss='sparse_categorical_crossentropy',
                  weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='weighted_accuracy')])
    return model
