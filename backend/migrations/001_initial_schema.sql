-- VISORA
-- Initial database schema

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Video library

CREATE TABLE videos (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    original_filename TEXT NOT NULL,
    storage_path TEXT NOT NULL UNIQUE,
    thumbnail_path TEXT,
    mime_type TEXT NOT NULL,
    file_size BIGINT NOT NULL CHECK (file_size > 0),
    duration_ms BIGINT CHECK (duration_ms > 0),
    width INTEGER CHECK (width > 0),
    height INTEGER CHECK (height > 0),
    fps DOUBLE PRECISION CHECK (fps > 0),
    status TEXT NOT NULL DEFAULT 'uploaded'
        CHECK (status IN (
            'uploaded', 'queued', 'processing',
            'completed', 'failed'
        )),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_videos_created
ON videos (created_at DESC);

CREATE INDEX idx_videos_status
ON videos (status);

-- 2. Processing jobs

CREATE TABLE processing_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id UUID NOT NULL REFERENCES videos(id)
        ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN (
            'queued', 'running', 'completed',
            'failed', 'cancelled'
        )),
    stage TEXT NOT NULL DEFAULT 'waiting',
    progress NUMERIC(5,2) NOT NULL DEFAULT 0
        CHECK (progress BETWEEN 0 AND 100),
    attempts INTEGER NOT NULL DEFAULT 0
        CHECK (attempts >= 0),
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_jobs_video
ON processing_jobs (video_id);

CREATE INDEX idx_jobs_queue
ON processing_jobs (status, created_at);

CREATE UNIQUE INDEX idx_one_active_job
ON processing_jobs (video_id)
WHERE status IN ('queued', 'running');

-- 3. Model registry

CREATE TABLE model_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    model_type TEXT NOT NULL
        CHECK (model_type IN (
            'encoder', 'classifier', 'ensemble'
        )),
    architecture TEXT NOT NULL,
    embedding_dimension INTEGER
        CHECK (embedding_dimension > 0),
    encoder_id UUID REFERENCES model_versions(id),
    artifact_path TEXT,
    configuration JSONB NOT NULL DEFAULT '{}',
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version),
    UNIQUE (id, embedding_dimension),
    CHECK (
        model_type <> 'encoder'
        OR embedding_dimension IS NOT NULL
    )
);

-- 4. ML experiments

CREATE TABLE experiments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_id UUID NOT NULL REFERENCES model_versions(id),
    experiment_name TEXT NOT NULL,
    dataset TEXT NOT NULL,
    training_samples INTEGER CHECK (training_samples > 0),
    validation_samples INTEGER CHECK (validation_samples > 0),
    test_samples INTEGER CHECK (test_samples > 0),
    epochs INTEGER CHECK (epochs > 0),
    best_epoch INTEGER CHECK (best_epoch > 0),
    hyperparameters JSONB NOT NULL DEFAULT '{}',
    validation_metrics JSONB NOT NULL DEFAULT '{}',
    test_metrics JSONB,
    training_history JSONB,
    training_seconds DOUBLE PRECISION
        CHECK (training_seconds >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (best_epoch <= epochs)
);

CREATE INDEX idx_experiments_model
ON experiments (model_id);

-- 5. Detected scenes

CREATE TABLE scenes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id UUID NOT NULL REFERENCES videos(id)
        ON DELETE CASCADE,
    scene_number INTEGER NOT NULL CHECK (scene_number >= 0),
    start_ms BIGINT NOT NULL CHECK (start_ms >= 0),
    end_ms BIGINT NOT NULL,
    thumbnail_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (end_ms > start_ms),
    UNIQUE (video_id, scene_number)
);

CREATE INDEX idx_scenes_timeline
ON scenes (video_id, start_ms);

-- 6. Extracted frames

CREATE TABLE frames (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scene_id UUID NOT NULL REFERENCES scenes(id)
        ON DELETE CASCADE,
    timestamp_ms BIGINT NOT NULL CHECK (timestamp_ms >= 0),
    image_path TEXT,
    is_keyframe BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (scene_id, timestamp_ms)
);

-- 7. Vector embeddings

CREATE TABLE embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    frame_id UUID NOT NULL REFERENCES frames(id)
        ON DELETE CASCADE,
    model_id UUID NOT NULL,
    dimension INTEGER NOT NULL
        CHECK (dimension IN (512, 768)),
    embedding VECTOR NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (vector_dims(embedding) = dimension),
    CHECK (vector_norm(embedding) > 0),
    FOREIGN KEY (model_id, dimension)
        REFERENCES model_versions(id, embedding_dimension),
    UNIQUE (frame_id, model_id)
);

CREATE INDEX idx_embeddings_model
ON embeddings (model_id);

-- 8. Scene classification predictions

CREATE TABLE scene_predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scene_id UUID NOT NULL REFERENCES scenes(id)
        ON DELETE CASCADE,
    model_id UUID NOT NULL REFERENCES model_versions(id),
    class_id INTEGER NOT NULL CHECK (class_id >= 0),
    class_name TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL
        CHECK (confidence BETWEEN 0 AND 1),
    prediction_rank INTEGER NOT NULL
        CHECK (prediction_rank > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (scene_id, model_id, prediction_rank),
    UNIQUE (scene_id, model_id, class_id)
);

CREATE INDEX idx_predictions_class
ON scene_predictions (class_id);

-- 9. Search history

CREATE TABLE search_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text TEXT NOT NULL
        CHECK (length(trim(query_text)) > 0),
    model_id UUID REFERENCES model_versions(id),
    video_id UUID REFERENCES videos(id)
        ON DELETE SET NULL,
    result_count INTEGER NOT NULL DEFAULT 0
        CHECK (result_count >= 0),
    execution_ms INTEGER CHECK (execution_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_search_history_created
ON search_history (created_at DESC);

-- 10. Saved video moments

CREATE TABLE bookmarks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id UUID NOT NULL REFERENCES videos(id)
        ON DELETE CASCADE,
    timestamp_ms BIGINT NOT NULL CHECK (timestamp_ms >= 0),
    title TEXT NOT NULL,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (video_id, timestamp_ms)
);

-- Automatic timestamp maintenance

CREATE FUNCTION update_modified_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER videos_updated_at
BEFORE UPDATE ON videos
FOR EACH ROW
EXECUTE FUNCTION update_modified_timestamp();

CREATE TRIGGER jobs_updated_at
BEFORE UPDATE ON processing_jobs
FOR EACH ROW
EXECUTE FUNCTION update_modified_timestamp();
