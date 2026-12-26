-- Prevent duplicate experiment imports

ALTER TABLE experiments
ADD CONSTRAINT experiments_model_name_unique
UNIQUE (model_id, experiment_name);
