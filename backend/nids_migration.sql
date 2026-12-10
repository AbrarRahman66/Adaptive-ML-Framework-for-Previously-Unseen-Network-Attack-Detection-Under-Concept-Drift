-- ADDITIVE migration for Rayan's `nids` database (MariaDB 10.4+).
-- Only adds NEW nullable columns, so his existing queries and data keep working.
-- Safe to run more than once. main.py also runs it on startup (AUTO_MIGRATE=1).

ALTER TABLE `predictions`
  ADD COLUMN IF NOT EXISTS `rf_pred`          TINYINT(1)  DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `rf_prob_attack`   FLOAT       DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `xgb_pred`         TINYINT(1)  DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `xgb_prob_attack`  FLOAT       DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `recon_error`      DOUBLE      DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `anomaly_flag`     TINYINT(1)  DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `final_verdict`    VARCHAR(30) DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS `created_at`       TIMESTAMP   NOT NULL DEFAULT current_timestamp();

ALTER TABLE predictions
  ADD COLUMN IF NOT EXISTS model_version VARCHAR(80) DEFAULT NULL;

ALTER TABLE predictions
  ADD COLUMN IF NOT EXISTS predicted_class VARCHAR(80) DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS class_probabilities JSON DEFAULT NULL;

CREATE TABLE IF NOT EXISTS adaptation_events (
  event_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  old_version VARCHAR(80) NOT NULL,
  candidate_version VARCHAR(100) NOT NULL,
  decision VARCHAR(20) NOT NULL,
  metrics JSON NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX (created_at),
  INDEX (candidate_version)
);


CREATE TABLE IF NOT EXISTS review_labels (
  review_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  flow_id BIGINT NOT NULL,
  label ENUM('attack','normal') NOT NULL,
  attack_family VARCHAR(80) DEFAULT NULL,
  analyst_notes TEXT DEFAULT NULL,
  source ENUM('analyst','simulated') NOT NULL DEFAULT 'analyst',
  pred_id BIGINT DEFAULT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_flow_review (flow_id),
  CONSTRAINT fk_review_flow FOREIGN KEY (flow_id) REFERENCES flows(flow_id) ON DELETE CASCADE
);

ALTER TABLE flows ADD COLUMN IF NOT EXISTS flow_context JSON DEFAULT NULL;
