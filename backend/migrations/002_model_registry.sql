-- VISORA model registry

INSERT INTO model_versions (
    name,
    version,
    model_type,
    architecture,
    embedding_dimension,
    configuration,
    is_active
)
VALUES (
    'clip-vit-base-patch32',
    '1.0.0',
    'encoder',
    'Vision Transformer B/32',
    512,
    '{
        "repository": "openai/clip-vit-base-patch32",
        "normalization": "L2",
        "pretrained": true,
        "frozen": true
    }'::jsonb,
    TRUE
);

INSERT INTO model_versions (
    name,
    version,
    model_type,
    architecture,
    encoder_id,
    artifact_path,
    configuration,
    is_active
)
SELECT
    'visora-scene-mlp',
    '2.0.0',
    'classifier',
    'SceneMLP',
    id,
    'models/checkpoints/visora_v2/mlp/best.pt',
    '{
        "input_dimension": 512,
        "hidden_layers": [1024, 512],
        "output_classes": 365,
        "dropout": 0.3,
        "activation": "ReLU",
        "batch_normalization": true,
        "best_epoch": 30,
        "dataset": "Places365",
        "trainable_parameters": 1240429
    }'::jsonb,
    TRUE
FROM model_versions
WHERE name = 'clip-vit-base-patch32'
AND version = '1.0.0';
