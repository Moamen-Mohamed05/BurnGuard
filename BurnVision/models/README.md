# Trained Model Bundle

`burn_model_bundle.joblib` is the active model artifact. It contains the
fitted preprocessing and ExtraTrees pipeline, ordered `base_feature_cols`
(46 descriptors), ordered `feature_cols` (107 engineered model inputs), class
names, model name, and validation accuracy. No separate legacy classifier or
scaler files are required.

The application loads the bundle through `services/model_loader.py`. Feature
extraction is performed by `services/feature_extractor.py` using
`services/dip_engine-v2.py`; the same ordered 107 values are used by live
prediction and shown on Feature Analysis.
