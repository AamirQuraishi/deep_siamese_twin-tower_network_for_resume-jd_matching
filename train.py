"""Three-class experiment. Never convert relative ranking labels into classes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras

from ranking import tokens

L = keras.layers
LIMIT = 140


@keras.utils.register_keras_serializable()
class MaskedMax(L.Layer):
    def call(self, x, mask=None):
        if mask is not None:
            x = tf.where(mask[:, :, None], x, tf.cast(-1e8, x.dtype))
        return tf.reduce_max(x, axis=1)

    def compute_mask(self, inputs, mask=None):
        return None


def build(vocab_size):
    embed = L.Embedding(vocab_size, 128, mask_zero=False, name="shared_embedding")
    encode = L.Bidirectional(L.LSTM(64, return_sequences=True), name="shared_bilstm")
    pool = MaskedMax()
    inputs = [L.Input((LIMIT,), dtype="int32", name=name) for name in ["resume", "job"]]
    def tower(x):
        mask = keras.ops.not_equal(x, 0)
        return pool(encode(embed(x), mask=mask), mask=mask)
    u, v = map(tower, inputs)
    diff = keras.ops.abs(u - v)
    x = L.Concatenate()([u, v, diff, u * v])
    for width in [128, 64]:
        x = L.Dropout(.3)(L.Dense(width, activation="relu")(x))
    return keras.Model(inputs, L.Dense(3, activation="softmax")(x))


def prepare(rows):
    # Group every connected component, including revised documents and shared jobs.
    parent, pairs, kept = {}, {}, []

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        r, j = [tuple(tokens(row[k])[:LIMIT]) for k in ("resume_text", "jd_text")]
        person, job = [row[k].strip().casefold() for k in ("applicant_id", "job_id")]
        label = int(row["match_label"])
        if not all([r, j, person, job]) or label not in (0, 1, 2):
            raise ValueError("Invalid text, ID or class")
        keys = [("person", person), ("job", job), ("text", r), ("text", j)]
        for key in keys[1:]:
            parent[root(key)] = root(keys[0])
        if (r, j) in pairs:
            if pairs[r, j] != label:
                raise ValueError("Conflicting duplicate")
            continue
        pairs[r, j] = label
        kept.append((r, j, label, keys[0]))
    groups = np.array([root(row[3])[1] for row in kept])
    if len(set(groups)) < 3:
        raise ValueError("Need independent components")
    y = np.array([row[2] for row in kept])
    # Select by sizes and class frequencies only, before any fitting.
    choices = []
    for seed in range(100):
        def split(idx, fraction):
            splitter = GroupShuffleSplit(1, test_size=fraction, random_state=seed)
            a, b = next(splitter.split(idx, groups=groups[idx]))
            return idx[a], idx[b]
        rest, test = split(np.arange(len(y)), .15)
        train, val = split(rest, .15 / .85)
        parts = (train, val, test)
        if all(len(set(y[p])) == 3 for p in parts):
            error = sum(abs(len(p)/len(y)-fraction) +
                        np.abs(np.bincount(y[p])/len(p)-np.bincount(y)/len(y)).sum()
                        for p, fraction in zip(parts, [.7, .15, .15]))
            choices.append((error, parts))
    if not choices:
        raise ValueError("No disjoint split covering all 3 classes")
    return kept, min(choices, key=lambda c: c[0])[1]


def encode(rows, vocab):
    return [keras.utils.pad_sequences([[vocab.get(t, 1) for t in row[k]] for row in rows],
                                      maxlen=LIMIT, padding="post", truncating="post")
            for k in (0, 1)]


def train(rows, out, smoke=False):
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    data, parts = prepare(rows)
    train, val, test = [[data[i] for i in part] for part in parts]
    counts = Counter(t for r, j, *_ in train for t in r+j)
    vocab = {w: i for i, (w, _) in enumerate(counts.most_common(14998), 2)}
    x, v, z = [encode(part, vocab) for part in (train, val, test)]
    # Reject accidental collisions after training-vocabulary OOV replacement.
    seen = set()
    for pair in (x, v, z):
        docs = {tuple(row) for side in pair for row in side}
        if docs & seen:
            raise ValueError("Encoded documents overlap after vocabulary truncation")
        seen |= docs
    y, vy, zy = [np.array([r[2] for r in part]) for part in (train, val, test)]
    weights = compute_class_weight("balanced", classes=np.arange(3), y=y)
    model = build(len(vocab)+2)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x, y, validation_data=(v, vy), epochs=1 if smoke else 30, batch_size=64,
                        class_weight=dict(enumerate(weights)), verbose=2,
                        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    out.mkdir(parents=True, exist_ok=False)
    model.save(out / "model.keras")
    config = dict(vocab=vocab, max_length=LIMIT, synthetic=smoke, seed=42, classes=["weak","medium","strong"])
    (out / "config.json").write_text(json.dumps(config))
    pred = model(z, training=False).numpy()
    loaded = keras.models.load_model(out / "model.keras", compile=False)
    np.testing.assert_allclose(pred, loaded(z, training=False).numpy(), atol=1e-6)
    start = perf_counter()
    labels = loaded(z, training=False).numpy().argmax(1)
    ms = (perf_counter()-start)*1000/len(zy)
    metrics = dict(synthetic=smoke, split_sizes=list(map(len, parts)), epochs=len(history.epoch),
                   batch_ms_per_pair=ms, confusion=confusion_matrix(zy, labels).tolist(),
                   scores=classification_report(zy, labels, output_dict=True, zero_division=0))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Synthetic execution check only" if smoke else metrics)


def predict(path, resume, job):
    config = json.loads((path / "config.json").read_text())
    if config["max_length"] != LIMIT or not tokens(resume) or not tokens(job):
        raise ValueError("Check configuration and nonempty inputs")
    model = keras.models.load_model(path / "model.keras", compile=False)
    row = (tokens(resume), tokens(job))
    scores = model(encode([row], config["vocab"]), training=False).numpy()[0]
    return dict(synthetic=config["synthetic"], scores=dict(zip(config["classes"], scores.tolist())))


def fixture():
    for n in range(60):
        yield dict(applicant_id=str(n), job_id=str(n), resume_text=f"developer area{n % 6} tool{n // 6} python",
                   jd_text=f"engineer area{n % 6} tool{n // 6} sql", match_label=n % 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--csv", type=Path)
    action.add_argument("--predict", type=Path, nargs=2)
    args = parser.parse_args()
    if args.predict:
        print(predict(args.directory, *(p.read_text() for p in args.predict)))
    elif args.smoke:
        train(fixture(), args.directory, True)
    else:
        with args.csv.open(encoding="utf-8-sig") as f:
            train(csv.DictReader(f), args.directory)
