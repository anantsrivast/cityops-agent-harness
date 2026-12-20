-- Domain-neutral: nothing here knows about any particular object, attribute or hazard.
-- New kinds of question need no schema change.

CREATE TABLE image (
  image_id          VARCHAR2(64) PRIMARY KEY,
  captured_at       TIMESTAMP NOT NULL,
  uri               VARCHAR2(1000) NOT NULL,
  metadata          JSON,                  -- site, camera, GPS, ... whatever the source provides
  caption           CLOB,
  pipeline_version  VARCHAR2(32)           -- which models produced the rows below
);

-- Layer 1: class-agnostic regions. One visual vector per region, so an attribute
-- stays attached to its object instead of blurring across the whole frame.
CREATE TABLE image_region (
  image_id    VARCHAR2(64) REFERENCES image,
  region_id   NUMBER,                      -- 0 = whole frame
  bbox        JSON,                        -- [x0, y0, x1, y1] in pixels
  area_frac   NUMBER,
  embedding   VECTOR(1152, FLOAT32),       -- image-text model (SigLIP2) on the crop
  PRIMARY KEY (image_id, region_id)
);

-- Layer 2: open-vocabulary scene graph written by a vision-language model.
CREATE TABLE image_object (
  image_id          VARCHAR2(64) REFERENCES image,
  object_id         NUMBER,
  phrase            VARCHAR2(400),         -- "white pickup truck, parked"
  attributes        JSON,                  -- free-form: {"color": "white", "state": "parked"}
  phrase_embedding  VECTOR(384, FLOAT32),  -- in-database text model
  PRIMARY KEY (image_id, object_id)
);

CREATE TABLE image_relation (
  image_id             VARCHAR2(64) REFERENCES image,
  subject_id           NUMBER,
  predicate            VARCHAR2(100),      -- "next to", "on top of", "operating"
  object_id            NUMBER,
  predicate_embedding  VECTOR(384, FLOAT32) -- so "beside" matches "next to"
);

CREATE VECTOR INDEX image_region_idx ON image_region (embedding)
  ORGANIZATION NEIGHBOR PARTITIONS DISTANCE DOT;
CREATE VECTOR INDEX image_object_idx ON image_object (phrase_embedding)
  ORGANIZATION INMEMORY NEIGHBOR GRAPH DISTANCE COSINE;
