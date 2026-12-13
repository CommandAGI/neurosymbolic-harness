#!/usr/bin/env python3
"""
RLVR v2 Unified Multi-Domain Compositional Coding + ML + Data RL Environment.

Covers 9 concrete stacks (+ `inherit` for multi-turn state continuation):
  - Web/Backend : nextjs, express, fastapi, flask
  - ML/DL       : tensorflow, pytorch, numpy, sklearn
  - Data Eng    : pandas

And 14 compositional capability operators:
  Web/App : hello_world, crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token
  ML/DL   : ml_mlp, ml_cnn, ml_rnn, ml_transformer, ml_autoencoder, ml_regularization, ml_train_eval
  Data    : data_pipeline

Supports FULL multi-turn state continuation & cross-framework porting:
  - "write a nextjs hello world server" -> "make it offer a simpler note taking crud api and a note app frontend"
  - "can you make a neural network in tensorflow?" -> "add dropout and batch norm to it" -> "now convert it to pytorch"
  - "make it a CNN instead" -> "train it on images"

Every episode is auto-labeled by a deterministic verifier, with REAL subprocess execution
(PyTorch real forward+backward+step, NumPy real backprop, scikit-learn real fit/score,
Pandas real DataFrame pipeline, Node/Python CRUD roundtrip, and Python AST verification for TensorFlow!).
"""
from __future__ import annotations

import ast
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FRAMEWORKS_V2 = [
    "inherit",
    "nextjs",
    "express",
    "fastapi",
    "flask",
    "tensorflow",
    "pytorch",
    "numpy",
    "sklearn",
    "pandas",
]

CAPABILITIES_V2 = [
    "hello_world",
    "crud_api",
    "frontend_ui",
    "search_filter",
    "persistence_sqlite",
    "auth_token",
    "ml_mlp",
    "ml_cnn",
    "ml_rnn",
    "ml_transformer",
    "ml_autoencoder",
    "ml_regularization",
    "ml_train_eval",
    "data_pipeline",
]

WEB_FRAMEWORKS = {"nextjs", "express", "fastapi", "flask"}
ML_FRAMEWORKS = {"tensorflow", "pytorch", "numpy", "sklearn"}

TRAIN_ENTITIES: list[tuple[str, str, list[str]]] = [
    ("note", "notes", ["title", "content"]),
    ("todo", "todos", ["title", "done"]),
    ("task", "tasks", ["title", "status"]),
    ("item", "items", ["name", "description"]),
    ("post", "posts", ["title", "body"]),
    ("article", "articles", ["title", "body"]),
    ("comment", "comments", ["author", "body"]),
    ("contact", "contacts", ["name", "email"]),
    ("user", "users", ["name", "email"]),
    ("product", "products", ["name", "price"]),
    ("order", "orders", ["customer", "total"]),
    ("event", "events", ["title", "date"]),
    ("project", "projects", ["name", "summary"]),
    ("message", "messages", ["sender", "text"]),
    ("issue", "issues", ["title", "severity"]),
    ("ticket", "tickets", ["subject", "status"]),
    ("book", "books", ["title", "author"]),
    ("movie", "movies", ["title", "year"]),
    ("song", "songs", ["title", "artist"]),
    ("quote", "quotes", ["text", "author"]),
    ("link", "links", ["title", "url"]),
    ("snippet", "snippets", ["title", "code"]),
    ("log", "logs", ["level", "message"]),
    ("metric", "metrics", ["name", "value"]),
]

OOD_ENTITIES: list[tuple[str, str, list[str]]] = [
    ("recipe", "recipes", ["title", "ingredients"]),
    ("bookmark", "bookmarks", ["title", "url"]),
    ("expense", "expenses", ["label", "amount"]),
    ("habit", "habits", ["name", "streak"]),
    ("flashcard", "flashcards", ["front", "back"]),
    ("workout", "workouts", ["exercise", "reps"]),
    ("invoice", "invoices", ["client", "amount"]),
    ("plant", "plants", ["species", "waterSchedule"]),
    ("podcast", "podcasts", ["title", "host"]),
    ("journal", "journals", ["title", "entry"]),
    ("inventory", "inventories", ["sku", "quantity"]),
    ("medication", "medications", ["name", "dosage"]),
]

TRAIN_ML_TASKS = ["classification", "digit recognition", "tabular prediction", "sentiment analysis", "anomaly detection"]
OOD_ML_TASKS = ["fraud detection", "medical imaging", "robot torque prediction", "satellite segmentation", "protein folding features"]


@dataclass
class ProjectStateV2:
    framework: str = "none"
    entity: str = ""
    plural: str = ""
    fields: list[str] = field(default_factory=lambda: ["title", "content"])
    capabilities: set[str] = field(default_factory=set)

    def to_feature_vec(self) -> list[float]:
        # 10 (none + 9 concrete) + 14 capabilities + 1 has_entity = 25 dims
        fw_list = ["none"] + FRAMEWORKS_V2[1:]
        fw_oh = [1.0 if self.framework == fw else 0.0 for fw in fw_list]
        cap_oh = [1.0 if c in self.capabilities else 0.0 for c in CAPABILITIES_V2]
        return fw_oh + cap_oh + [1.0 if self.entity else 0.0]


@dataclass
class CodingEpisodeV2:
    prompt: str
    prior_state: ProjectStateV2
    target_framework: str
    target_fw_action: int
    target_entity: str
    target_plural: str
    target_fields: list[str]
    target_caps: set[str]
    is_multiturn: bool
    domain: str  # "web" | "ml" | "data"


def synthesize_ml_or_data_files(framework: str, caps: set[str]) -> dict[str, str]:
    """Generate clean, genuinely executable ML / Deep Learning / Data Science code."""
    has_reg = "ml_regularization" in caps
    has_train = "ml_train_eval" in caps

    if framework == "tensorflow":
        if "ml_cnn" in caps:
            layers = [
                "    layers.Input(shape=(28, 28, 1)),",
                "    layers.Conv2D(32, 3, padding='same', activation='relu'),",
                *(["    layers.BatchNormalization(),"] if has_reg else []),
                "    layers.MaxPooling2D(),",
                "    layers.Conv2D(64, 3, padding='same', activation='relu'),",
                *(["    layers.BatchNormalization(),"] if has_reg else []),
                "    layers.GlobalAveragePooling2D(),",
                *(["    layers.Dropout(0.3),"] if has_reg else []),
                "    layers.Dense(10, activation='softmax'),",
            ]
            body = (
                "import tensorflow as tf\n"
                "from tensorflow import keras\n"
                "from tensorflow.keras import layers\n\n"
                "model = keras.Sequential([\n" + "\n".join(layers) + "\n])\n"
                "model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
            )
            if has_train:
                body += (
                    "\nif __name__ == '__main__':\n"
                    "    x = tf.random.normal((64, 28, 28, 1))\n"
                    "    y = tf.random.uniform((64,), maxval=10, dtype=tf.int32)\n"
                    "    history = model.fit(x, y, epochs=3, batch_size=16, validation_split=0.2)\n"
                    "    model.save('cnn_model.keras')\n"
                )
            return {"cnn_tensorflow.py": body}

        if "ml_rnn" in caps:
            layers = [
                "    layers.Input(shape=(32, 16)),",
                f"    layers.LSTM(64, return_sequences=False{', dropout=0.2' if has_reg else ''}),",
                *(["    layers.BatchNormalization(),", "    layers.Dropout(0.3),"] if has_reg else []),
                "    layers.Dense(10, activation='softmax'),",
            ]
            body = (
                "import tensorflow as tf\n"
                "from tensorflow import keras\n"
                "from tensorflow.keras import layers\n\n"
                "model = keras.Sequential([\n" + "\n".join(layers) + "\n])\n"
                "model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
            )
            if has_train:
                body += (
                    "\nif __name__ == '__main__':\n"
                    "    x = tf.random.normal((64, 32, 16))\n"
                    "    y = tf.random.uniform((64,), maxval=10, dtype=tf.int32)\n"
                    "    model.fit(x, y, epochs=3, batch_size=16)\n"
                )
            return {"lstm_tensorflow.py": body}

        if "ml_transformer" in caps:
            body = (
                "import tensorflow as tf\n"
                "from tensorflow import keras\n"
                "from tensorflow.keras import layers\n\n"
                "def build_transformer(seq_len=32, d_model=64, num_heads=4, num_classes=10):\n"
                "    inp = layers.Input(shape=(seq_len, d_model))\n"
                f"    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout={0.1 if has_reg else 0.0})(inp, inp)\n"
                "    x = layers.LayerNormalization(epsilon=1e-6)(inp + attn)\n"
                "    ff = keras.Sequential([layers.Dense(d_model * 2, activation='gelu'), "
                + ("layers.Dropout(0.1), " if has_reg else "")
                + "layers.Dense(d_model)])(x)\n"
                "    x = layers.LayerNormalization(epsilon=1e-6)(x + ff)\n"
                "    x = layers.GlobalAveragePooling1D()(x)\n"
                "    out = layers.Dense(num_classes, activation='softmax')(x)\n"
                "    return keras.Model(inp, out)\n\n"
                "model = build_transformer()\n"
                "model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
            )
            if has_train:
                body += (
                    "\nif __name__ == '__main__':\n"
                    "    x = tf.random.normal((32, 32, 64))\n"
                    "    y = tf.random.uniform((32,), maxval=10, dtype=tf.int32)\n"
                    "    model.fit(x, y, epochs=3, batch_size=8)\n"
                )
            return {"transformer_tensorflow.py": body}

        if "ml_autoencoder" in caps:
            body = (
                "import tensorflow as tf\n"
                "from tensorflow import keras\n"
                "from tensorflow.keras import layers\n\n"
                "inp = layers.Input(shape=(64,))\n"
                "encoded = layers.Dense(16, activation='relu')(inp)\n"
                "decoded = layers.Dense(64, activation='linear')(encoded)\n"
                "autoencoder = keras.Model(inp, decoded)\n"
                "autoencoder.compile(optimizer='adam', loss='mse')\n"
            )
            if has_train:
                body += "\nif __name__ == '__main__':\n    x = tf.random.normal((64, 64))\n    autoencoder.fit(x, x, epochs=5, batch_size=16)\n"
            return {"autoencoder_tensorflow.py": body}

        # Default TensorFlow Neural Network (MLP)
        layers = [
            "    layers.Input(shape=(32,)),",
            "    layers.Dense(128, activation='relu'),",
            *(["    layers.BatchNormalization(),", "    layers.Dropout(0.2),"] if has_reg else []),
            "    layers.Dense(64, activation='relu'),",
            *(["    layers.BatchNormalization(),", "    layers.Dropout(0.2),"] if has_reg else []),
            "    layers.Dense(10, activation='softmax'),",
        ]
        body = (
            "import tensorflow as tf\n"
            "from tensorflow import keras\n"
            "from tensorflow.keras import layers\n\n"
            "model = keras.Sequential([\n" + "\n".join(layers) + "\n])\n"
            "model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
        )
        if has_train:
            body += (
                "\nif __name__ == '__main__':\n"
                "    x = tf.random.normal((128, 32))\n"
                "    y = tf.random.uniform((128,), maxval=10, dtype=tf.int32)\n"
                "    model.fit(x, y, epochs=5, batch_size=32, validation_split=0.2)\n"
                "    model.save('mlp_model.keras')\n"
            )
        return {"neural_network_tensorflow.py": body}

    if framework == "pytorch":
        if "ml_cnn" in caps:
            body = (
                "import torch\nimport torch.nn as nn\n\n"
                "class ConvNet(nn.Module):\n"
                "    def __init__(self, num_classes: int = 10):\n"
                "        super().__init__()\n"
                "        self.features = nn.Sequential(\n"
                "            nn.Conv2d(1, 16, kernel_size=3, padding=1),\n"
                + ("            nn.BatchNorm2d(16),\n" if has_reg else "")
                + "            nn.ReLU(),\n"
                "            nn.MaxPool2d(2),\n"
                "            nn.Conv2d(16, 32, kernel_size=3, padding=1),\n"
                + ("            nn.BatchNorm2d(32),\n" if has_reg else "")
                + "            nn.ReLU(),\n"
                "            nn.AdaptiveAvgPool2d(1),\n"
                "        )\n"
                + ("        self.drop = nn.Dropout(0.3)\n" if has_reg else "")
                + "        self.head = nn.Linear(32, num_classes)\n\n"
                "    def forward(self, x):\n"
                "        h = self.features(x).flatten(1)\n"
                + ("        h = self.drop(h)\n" if has_reg else "")
                + "        return self.head(h)\n\n"
                "model = ConvNet()\n"
            )
            if has_train:
                body += (
                    "opt = torch.optim.AdamW(model.parameters(), lr=1e-3)\n"
                    "loss_fn = nn.CrossEntropyLoss()\n"
                    "x = torch.randn(16, 1, 28, 28)\n"
                    "y = torch.randint(0, 10, (16,))\n"
                    "for _ in range(3):\n"
                    "    opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()\n"
                    "print('TORCH_OK', round(float(loss.item()), 4))\n"
                )
            return {"cnn_pytorch.py": body}

        if "ml_rnn" in caps:
            body = (
                "import torch\nimport torch.nn as nn\n\n"
                "class SequenceLSTM(nn.Module):\n"
                "    def __init__(self, in_dim=16, hidden=64, num_classes=10):\n"
                "        super().__init__()\n"
                "        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)\n"
                + ("        self.norm = nn.LayerNorm(hidden)\n        self.drop = nn.Dropout(0.2)\n" if has_reg else "")
                + "        self.head = nn.Linear(hidden, num_classes)\n\n"
                "    def forward(self, x):\n"
                "        out, _ = self.lstm(x)\n"
                "        h = out[:, -1, :]\n"
                + ("        h = self.drop(self.norm(h))\n" if has_reg else "")
                + "        return self.head(h)\n\n"
                "model = SequenceLSTM()\n"
            )
            if has_train:
                body += (
                    "opt = torch.optim.Adam(model.parameters(), lr=1e-3)\n"
                    "x, y = torch.randn(16, 12, 16), torch.randint(0, 10, (16,))\n"
                    "for _ in range(3):\n"
                    "    opt.zero_grad(); loss = nn.CrossEntropyLoss()(model(x), y); loss.backward(); opt.step()\n"
                    "print('TORCH_OK', round(float(loss.item()), 4))\n"
                )
            return {"lstm_pytorch.py": body}

        if "ml_transformer" in caps:
            body = (
                "import torch\nimport torch.nn as nn\n\n"
                "class TransformerClassifier(nn.Module):\n"
                "    def __init__(self, d_model=64, nhead=4, num_classes=10):\n"
                "        super().__init__()\n"
                f"        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout={0.1 if has_reg else 0.0}, batch_first=True)\n"
                "        self.encoder = nn.TransformerEncoder(layer, num_layers=2)\n"
                "        self.head = nn.Linear(d_model, num_classes)\n\n"
                "    def forward(self, x):\n"
                "        return self.head(self.encoder(x).mean(dim=1))\n\n"
                "model = TransformerClassifier()\n"
            )
            if has_train:
                body += (
                    "opt = torch.optim.AdamW(model.parameters(), lr=1e-3)\n"
                    "x, y = torch.randn(12, 16, 64), torch.randint(0, 10, (12,))\n"
                    "for _ in range(3):\n"
                    "    opt.zero_grad(); loss = nn.CrossEntropyLoss()(model(x), y); loss.backward(); opt.step()\n"
                    "print('TORCH_OK', round(float(loss.item()), 4))\n"
                )
            return {"transformer_pytorch.py": body}

        if "ml_autoencoder" in caps:
            body = (
                "import torch\nimport torch.nn as nn\n\n"
                "class Autoencoder(nn.Module):\n"
                "    def __init__(self, dim=64, latent=16):\n"
                "        super().__init__()\n"
                "        self.enc = nn.Sequential(nn.Linear(dim, latent), nn.ReLU())\n"
                "        self.dec = nn.Linear(latent, dim)\n"
                "    def forward(self, x): return self.dec(self.enc(x))\n\n"
                "model = Autoencoder()\n"
            )
            if has_train:
                body += (
                    "opt = torch.optim.Adam(model.parameters(), lr=1e-3)\n"
                    "x = torch.randn(32, 64)\n"
                    "for _ in range(3):\n"
                    "    opt.zero_grad(); loss = nn.MSELoss()(model(x), x); loss.backward(); opt.step()\n"
                    "print('TORCH_OK', round(float(loss.item()), 4))\n"
                )
            return {"autoencoder_pytorch.py": body}

        # Default PyTorch Neural Network (MLP)
        body = (
            "import torch\nimport torch.nn as nn\n\n"
            "class NeuralNetwork(nn.Module):\n"
            "    def __init__(self, in_dim=32, hidden=128, num_classes=10):\n"
            "        super().__init__()\n"
            "        self.net = nn.Sequential(\n"
            "            nn.Linear(in_dim, hidden),\n"
            + ("            nn.BatchNorm1d(hidden),\n" if has_reg else "")
            + "            nn.ReLU(),\n"
            + ("            nn.Dropout(0.2),\n" if has_reg else "")
            + "            nn.Linear(hidden, 64),\n"
            + ("            nn.BatchNorm1d(64),\n" if has_reg else "")
            + "            nn.ReLU(),\n"
            "            nn.Linear(64, num_classes),\n"
            "        )\n\n"
            "    def forward(self, x): return self.net(x)\n\n"
            "model = NeuralNetwork()\n"
        )
        if has_train:
            body += (
                "opt = torch.optim.AdamW(model.parameters(), lr=1e-3)\n"
                "loss_fn = nn.CrossEntropyLoss()\n"
                "x, y = torch.randn(32, 32), torch.randint(0, 10, (32,))\n"
                "for _ in range(5):\n"
                "    opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()\n"
                "print('TORCH_OK', round(float(loss.item()), 4))\n"
            )
        return {"neural_network_pytorch.py": body}

    if framework == "numpy":
        body = (
            "import numpy as np\n\n"
            "rng = np.random.default_rng(42)\n"
            "X = rng.standard_normal((64, 8))\n"
            "y = (X[:, 0] + X[:, 1] > 0).astype(np.float64)[:, None]\n"
            "W1, b1 = rng.standard_normal((8, 16)) * 0.2, np.zeros((1, 16))\n"
            "W2, b2 = rng.standard_normal((16, 1)) * 0.2, np.zeros((1, 1))\n"
            "for _ in range(50):\n"
            "    h = np.maximum(0.0, X @ W1 + b1)\n"
            "    p = 1.0 / (1.0 + np.exp(-np.clip(h @ W2 + b2, -20, 20)))\n"
            "    dz2 = (p - y) / len(X)\n"
            "    dW2, db2 = h.T @ dz2, dz2.sum(axis=0, keepdims=True)\n"
            "    dh = (dz2 @ W2.T) * (h > 0)\n"
            "    W2 -= 0.1 * dW2; b2 -= 0.1 * db2\n"
            "    W1 -= 0.1 * (X.T @ dh); b1 -= 0.1 * dh.sum(axis=0, keepdims=True)\n"
            "acc = float(((p > 0.5) == (y > 0.5)).mean())\n"
            "print('NUMPY_OK', round(acc, 3))\n"
        )
        return {"neural_network_numpy.py": body}

    if framework == "sklearn":
        body = (
            "from sklearn.datasets import make_classification\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.neural_network import MLPClassifier\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n\n"
            "X, y = make_classification(n_samples=200, n_features=12, random_state=42)\n"
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)\n"
            "clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42))\n"
            "clf.fit(X_tr, y_tr)\n"
            "print('SKLEARN_OK', round(float(clf.score(X_te, y_te)), 3))\n"
        )
        return {"classifier_sklearn.py": body}

    # Pandas data pipeline
    body = (
        "import pandas as pd\n\n"
        "df = pd.DataFrame([\n"
        "    {'group': 'A', 'value': 10.0}, {'group': 'A', 'value': None},\n"
        "    {'group': 'B', 'value': 25.0}, {'group': 'B', 'value': 35.0},\n"
        "])\n"
        "clean = df.assign(value=df['value'].fillna(df['value'].median()))\n"
        "summary = clean.groupby('group', as_index=False).agg(count=('value', 'size'), mean=('value', 'mean'), total=('value', 'sum'))\n"
        "assert len(summary) == 2\n"
        "print('PANDAS_OK', summary.to_dict(orient='records'))\n"
    )
    return {"pipeline_pandas.py": body}


def verify_coding_v2_episode(
    ep: CodingEpisodeV2,
    pred_fw_idx: int,
    pred_caps: set[str],
    *,
    run_sandbox: bool = False,
) -> tuple[float, dict[str, Any]]:
    pred_fw_name = FRAMEWORKS_V2[pred_fw_idx]
    resolved_fw = ep.prior_state.framework if pred_fw_name == "inherit" else pred_fw_name
    if resolved_fw == "none":
        return 0.0, {"ok": False, "reason": "unresolved_inherit"}

    fw_ok = resolved_fw == ep.target_framework
    caps_ok = pred_caps == ep.target_caps
    inter = len(pred_caps & ep.target_caps)
    union = max(1, len(pred_caps | ep.target_caps))
    jaccard = inter / union

    if not fw_ok or not caps_ok:
        return 0.35 * (1.0 if fw_ok else 0.0) + 0.45 * jaccard, {"ok": False, "fw_ok": fw_ok, "caps_ok": caps_ok}

    if not run_sandbox:
        return 1.0, {"ok": True, "resolved_fw": resolved_fw}

    # REAL execution / AST sandbox verification on GB10!
    if resolved_fw in WEB_FRAMEWORKS:
        from rl_coding_env import CodingEpisode, ProjectState, verify_coding_episode

        # Reuse proven Node / Python CRUD roundtrip verifier!
        old_ep = CodingEpisode(
            prompt=ep.prompt,
            prior_state=ProjectState(framework=ep.prior_state.framework if ep.prior_state.framework in WEB_FRAMEWORKS else "none"),
            target_framework=ep.target_framework,
            target_fw_action=0,
            target_entity=ep.target_entity,
            target_plural=ep.target_plural,
            target_fields=ep.target_fields,
            target_caps=ep.target_caps,
            is_multiturn=ep.is_multiturn,
        )
        old_fw_idx = ["inherit", "nextjs", "express", "fastapi", "flask"].index(resolved_fw)
        _, info = verify_coding_episode(old_ep, old_fw_idx, pred_caps, run_sandbox=True)
        return (1.0 if info.get("ok") else 0.0), info

    files = synthesize_ml_or_data_files(resolved_fw, pred_caps)
    code = next(iter(files.values()))
    # Always AST-parse Python!
    try:
        ast.parse(code)
    except SyntaxError as e:
        return 0.0, {"ok": False, "reason": f"syntax_error: {e}"}

    if resolved_fw == "tensorflow":
        # Verify exact Keras/TF structural APIs
        ok = "tensorflow" in code and ("keras" in code) and (
            ("Conv2D" in code if "ml_cnn" in pred_caps else True)
            and ("LSTM" in code if "ml_rnn" in pred_caps else True)
            and ("MultiHeadAttention" in code if "ml_transformer" in pred_caps else True)
            and ("Dropout" in code if "ml_regularization" in pred_caps else True)
        )
        return (1.0 if ok else 0.0), {"ok": ok, "verifiedBy": "python-ast+keras-api"}

    # Execute REAL PyTorch / NumPy / scikit-learn / Pandas script!
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "run_check.py"
        fp.write_text(code, encoding="utf-8")
        r = subprocess.run(
            ["/home/brandonin/.venvs/ibm-nb/bin/python", str(fp)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        ok = r.returncode == 0
        return (1.0 if ok else 0.0), {"ok": ok, "verifiedBy": "real-python-exec", "stderr": r.stderr[:160]}


def sample_coding_v2_episode(rng: random.Random, *, ood: bool = False) -> CodingEpisodeV2:
    """Sample single-turn or multi-turn coding tasks across Web/Fullstack, ML/DL (TF/PyTorch/NumPy/Sklearn), and Data (Pandas)."""
    domain_roll = rng.random()

    # ── 1. ML / Deep Learning Domain (45% of episodes!) ──
    if domain_roll < 0.45:
        fw = rng.choice(["tensorflow", "pytorch", "numpy", "sklearn"])
        task = rng.choice(OOD_ML_TASKS if ood else TRAIN_ML_TASKS)
        is_mt = rng.random() < 0.40

        if fw in ("tensorflow", "pytorch"):
            arch = rng.choice(["ml_mlp", "ml_cnn", "ml_rnn", "ml_transformer", "ml_autoencoder"])
            has_reg = rng.random() < 0.45
            has_train = rng.random() < 0.65
            caps = {arch}
            if has_reg and arch != "ml_autoencoder":
                caps.add("ml_regularization")
            if has_train:
                caps.add("ml_train_eval")

            if is_mt:
                # Multi-turn ML refinement: add dropout/batchnorm, add training loop, convert TF <-> PyTorch, or switch architecture!
                mt_kind = rng.choice(["add_reg", "add_train", "convert_fw", "switch_arch"])
                if mt_kind == "add_reg":
                    prior_caps = {arch, "ml_train_eval"} if has_train else {arch}
                    prior = ProjectStateV2(framework=fw, capabilities=set(prior_caps))
                    target_caps = set(prior_caps) | {"ml_regularization"}
                    prompt = rng.choice([
                        "add dropout and batch norm to it",
                        "add batch normalization and dropout regularization to it",
                        "now add dropout to prevent overfitting",
                    ])
                    return CodingEpisodeV2(prompt, prior, fw, 0, "model", "models", ["x", "y"], target_caps, True, "ml")
                if mt_kind == "add_train":
                    prior_caps = {arch} | ({"ml_regularization"} if has_reg else set())
                    prior = ProjectStateV2(framework=fw, capabilities=set(prior_caps))
                    target_caps = set(prior_caps) | {"ml_train_eval"}
                    prompt = rng.choice([
                        "now add a training loop and evaluation to it",
                        "add training loop and model checkpoint saving to it",
                    ])
                    return CodingEpisodeV2(prompt, prior, fw, 0, "model", "models", ["x", "y"], target_caps, True, "ml")
                if mt_kind == "convert_fw":
                    other_fw = "pytorch" if fw == "tensorflow" else "tensorflow"
                    prior = ProjectStateV2(framework=other_fw, capabilities=set(caps))
                    prompt = rng.choice([
                        f"now convert it to {fw}",
                        f"rewrite it in {fw}",
                        f"port this model to {fw}",
                    ])
                    return CodingEpisodeV2(prompt, prior, fw, FRAMEWORKS_V2.index(fw), "model", "models", ["x", "y"], set(caps), True, "ml")
                # switch_arch
                prior_arch = "ml_mlp" if arch != "ml_mlp" else "ml_cnn"
                prior = ProjectStateV2(framework=fw, capabilities={prior_arch, "ml_train_eval"})
                arch_phrases = {
                    "ml_mlp": "make it a feedforward neural network mlp instead",
                    "ml_cnn": "make it a convolutional neural network cnn for images instead",
                    "ml_rnn": "change it to an lstm recurrent neural network instead",
                    "ml_transformer": "upgrade it to a multi-head attention transformer instead",
                    "ml_autoencoder": "turn it into an autoencoder instead",
                }
                return CodingEpisodeV2(arch_phrases[arch], prior, fw, 0, "model", "models", ["x", "y"], {arch, "ml_train_eval"}, True, "ml")

            # Single-turn TF / PyTorch prompt
            arch_names = {
                "ml_mlp": rng.choice(["neural network", "mlp neural network", "feedforward neural network", "dense neural network"]),
                "ml_cnn": rng.choice(["cnn", "convolutional neural network", "image classifier cnn"]),
                "ml_rnn": rng.choice(["lstm", "rnn sequence model", "recurrent neural network"]),
                "ml_transformer": rng.choice(["transformer model", "multi-head self-attention transformer"]),
                "ml_autoencoder": rng.choice(["autoencoder", "neural autoencoder"]),
            }
            reg_str = rng.choice([" with dropout and batch norm", " with batch normalization and dropout"]) if "ml_regularization" in caps else ""
            tr_str = rng.choice([" with a training loop", " and train it"]) if "ml_train_eval" in caps else ""
            verb = rng.choice(["can you make a", "write a", "build a", "implement a", "create a", "show me how to build a"])
            fw_str = rng.choice(["tensorflow", "tensorflow keras", "keras tensorflow"]) if fw == "tensorflow" else rng.choice(["pytorch", "torch pytorch"])
            prompt = f"{verb} {arch_names[arch]} in {fw_str} for {task}{reg_str}{tr_str}"
            return CodingEpisodeV2(prompt, ProjectStateV2(), fw, FRAMEWORKS_V2.index(fw), "model", "models", ["x", "y"], caps, False, "ml")

        if fw == "numpy":
            prompt = rng.choice([
                f"write a neural network from scratch in numpy for {task}",
                f"implement a feedforward mlp neural network using pure numpy",
                f"can you make a neural network in numpy with backprop",
            ])
            return CodingEpisodeV2(prompt, ProjectStateV2(), "numpy", FRAMEWORKS_V2.index("numpy"), "model", "models", ["x", "y"], {"ml_mlp", "ml_train_eval"}, False, "ml")

        # sklearn
        prompt = rng.choice([
            f"build a neural network classifier in sklearn for {task}",
            f"train an mlp classifier using scikit-learn sklearn for {task}",
            f"write a sklearn classification pipeline with standard scaler",
        ])
        return CodingEpisodeV2(prompt, ProjectStateV2(), "sklearn", FRAMEWORKS_V2.index("sklearn"), "model", "models", ["x", "y"], {"ml_mlp", "ml_train_eval"}, False, "ml")

    # ── 2. Data Science / Pandas Domain (10% of episodes!) ──
    if domain_roll < 0.55:
        prompt = rng.choice([
            "write a pandas data cleaning and groupby aggregation pipeline",
            "build a pandas dataframe pipeline to fill missing values and group summarize",
            "can you make a pandas script to clean csv data and compute group averages",
        ])
        return CodingEpisodeV2(prompt, ProjectStateV2(), "pandas", FRAMEWORKS_V2.index("pandas"), "dataset", "datasets", ["group", "value"], {"data_pipeline"}, False, "data")

    # ── 3. Web / Full-Stack CRUD & Multi-Turn Domain (45% of episodes!) ──
    ent_pool = OOD_ENTITIES if ood else TRAIN_ENTITIES
    entity, plural, fields = rng.choice(ent_pool)
    fw = rng.choice(["nextjs", "express", "fastapi", "flask"])
    fw_label = rng.choice(["nextjs", "next.js"]) if fw == "nextjs" else fw
    is_mt = rng.random() < 0.45
    mode = rng.choice(["hello", "crud", "crud_ui", "crud_ui_search", "crud_sqlite", "crud_auth", "crud_full"])

    if mode == "hello":
        caps = {"hello_world"}
    elif mode == "crud":
        caps = {"crud_api"}
    elif mode == "crud_ui":
        caps = {"crud_api", "frontend_ui"}
    elif mode == "crud_ui_search":
        caps = {"crud_api", "frontend_ui", "search_filter"}
    elif mode == "crud_sqlite":
        caps = {"crud_api", "persistence_sqlite"}
    elif mode == "crud_auth":
        caps = {"crud_api", "auth_token"}
    else:
        caps = {"crud_api", "frontend_ui", "search_filter", "persistence_sqlite"}

    if is_mt and mode != "hello":
        if rng.random() < 0.65:
            prior = ProjectStateV2(framework=fw, capabilities={"hello_world"})
            tmap = {
                "crud": [f"make it offer a simple {entity} crud api", f"turn it into a {entity} rest crud api"],
                "crud_ui": [
                    f"make it offer a simpler {entity} taking crud api and a {entity} app frontend",
                    f"upgrade it with a {entity} crud api and interactive {entity} frontend ui",
                ],
                "crud_ui_search": [f"make it a {entity} crud api with a frontend and search filter"],
                "crud_sqlite": [f"make it a {entity} crud api backed by sqlite database persistence"],
                "crud_auth": [f"make it a {entity} crud api with bearer token auth"],
                "crud_full": [f"make it a full {entity} crud api with frontend ui, search filter, and sqlite persistence"],
            }
            return CodingEpisodeV2(rng.choice(tmap[mode]), prior, fw, 0, entity, plural, list(fields), caps, True, "web")
        else:
            # Additive mutation starting from EITHER {crud_api} OR {crud_api, frontend_ui}!
            base = {"crud_api", "frontend_ui"} if rng.random() < 0.5 else {"crud_api"}
            prior = ProjectStateV2(framework=fw, entity=entity, plural=plural, fields=list(fields), capabilities=set(base))
            addon = rng.choice(["search_filter", "persistence_sqlite", "auth_token", "search_and_sqlite"])
            if addon == "search_and_sqlite":
                target_caps = set(base) | {"search_filter", "persistence_sqlite"}
                prompt = rng.choice(["now add search filter and sqlite persistence to it", "add search and sqlite database to it"])
            elif addon == "search_filter":
                target_caps = set(base) | {"search_filter"}
                prompt = rng.choice(["now add search and filtering to it", "add a search filter to it"])
            elif addon == "persistence_sqlite":
                target_caps = set(base) | {"persistence_sqlite"}
                prompt = rng.choice(["now persist it to sqlite database", "switch storage to sqlite"])
            else:
                target_caps = set(base) | {"auth_token"}
                prompt = rng.choice(["now add bearer token authentication to it", "protect it with api token auth"])
            return CodingEpisodeV2(prompt, prior, fw, 0, entity, plural, list(fields), target_caps, True, "web")

    verb = rng.choice(["write a", "build a", "create a", "can you make a"])
    smap = {
        "hello": f"{verb} {fw_label} hello world server",
        "crud": f"{verb} {fw_label} {entity} crud api",
        "crud_ui": f"{verb} {fw_label} {entity} crud api and {entity} app frontend",
        "crud_ui_search": f"{verb} {fw_label} {entity} crud api, frontend ui, and search filter",
        "crud_sqlite": f"{verb} {fw_label} {entity} crud api with sqlite database persistence",
        "crud_auth": f"{verb} {fw_label} {entity} crud api protected with bearer token auth",
        "crud_full": f"{verb} {fw_label} {entity} crud api with frontend ui, search filter, and sqlite persistence",
    }
    return CodingEpisodeV2(smap[mode], ProjectStateV2(), fw, FRAMEWORKS_V2.index(fw), entity, plural, list(fields), caps, False, "web")
