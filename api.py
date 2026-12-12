"""
CardioAudit API: a thin Flask wrapper around gqa_twin_study.py (same folder).

gqa_twin_study.py is a study script and has no API of its own, so this file reuses its
Preprocessor, GQANet, train_model and predict, trains the models once on heart.csv,
and serves them. It also serves the web page, so the page and API share one origin.

  pip install -r requirements.txt
  python api.py --csv heart.csv                # trains LR + hybrid + twin (cached after first run)
  python api.py --csv heart.csv --lr-only      # fast start, logistic regression only
  open http://127.0.0.1:8000

POST /api/predict   {"patients":[{age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope}, ...]}
 -> {"results":[{"risk":0.66,"contributions":[{feature,detail,value}],"models":{"hybrid":..,"twin":..}}]}
Codes: sex 1=M 0=F | cp 0-3 = TA,ATA,NAP,ASY | restecg 0-2 = Normal,ST,LVH | slope 0-2 = Up,Flat,Down | fbs, exang 0/1
"""
import argparse, os
import numpy as np, pandas as pd, torch
from flask import Flask, jsonify, request, send_from_directory
from sklearn.linear_model import LogisticRegression
import gqa_twin_study as g

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
S = {}  # trained objects
CP, ECG, SLOPE = ["TA", "ATA", "NAP", "ASY"], ["Normal", "ST", "LVH"], ["Up", "Flat", "Down"]
CP_L = ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"]
NAMES = {"Age": "Age", "Sex": "Sex", "ChestPainType": "Chest pain type", "RestingBP": "Resting BP",
         "Cholesterol": "Cholesterol", "FastingBS": "Fasting blood sugar", "RestingECG": "Resting ECG",
         "MaxHR": "Max heart rate", "ExerciseAngina": "Exercise angina", "Oldpeak": "Oldpeak", "ST_Slope": "ST slope"}
MAX_ROWS = 1000


def to_raw(p):
    """Frontend codes -> the raw heart.csv format that Preprocessor expects."""
    f = lambda k: float(p[k])
    return {"Age": f("age"), "Sex": "M" if f("sex") == 1 else "F", "ChestPainType": CP[int(f("cp"))],
            "RestingBP": f("trestbps"), "Cholesterol": f("chol"), "FastingBS": int(f("fbs")),
            "RestingECG": ECG[int(f("restecg"))], "MaxHR": f("thalach"),
            "ExerciseAngina": "Y" if f("exang") == 1 else "N", "Oldpeak": f("oldpeak"),
            "ST_Slope": SLOPE[int(f("slope"))]}


def detail(r):
    return {"Age": f"{r['Age']:g} yrs", "Sex": "Male" if r["Sex"] == "M" else "Female",
            "ChestPainType": CP_L[CP.index(r["ChestPainType"])], "RestingBP": f"{r['RestingBP']:g} mm Hg",
            "Cholesterol": "0 (missing)" if r["Cholesterol"] == 0 else f"{r['Cholesterol']:g} mg/dL",
            "FastingBS": "> 120 mg/dL: " + ("yes" if r["FastingBS"] else "no"), "RestingECG": r["RestingECG"],
            "MaxHR": f"{r['MaxHR']:g} bpm", "ExerciseAngina": "Yes" if r["ExerciseAngina"] == "Y" else "No",
            "Oldpeak": f"{r['Oldpeak']:g} mm", "ST_Slope": r["ST_Slope"]}


def build(csv, epochs, layers, neural):
    df = g.load_data(csv)
    y = df[g.TARGET].to_numpy()
    prep = g.Preprocessor().fit(df)
    X = prep.transform(df)
    S.update(prep=prep, lr=LogisticRegression(max_iter=2000).fit(X, y), base=X.mean(0), nets={})
    if not neural:
        return
    col_feat = prep.col_feature_idx
    grp = {f: gi for gi, fs in enumerate(g.GROUPS.values()) for f in fs}
    col_group = np.array([grp[g.FEATURES[f]] for f in col_feat])
    cache = os.path.join(HERE, f"model_cache_e{epochs}_l{layers}.pt")
    saved = torch.load(cache) if os.path.exists(cache) else {}
    for v in ("hybrid", "twin"):
        m = g.GQANet(X.shape[1], col_feat, col_group, middle=v, n_layers=layers)
        if v in saved:
            m.load_state_dict(saved[v])
        else:
            print(f"[api] training {v} ({epochs} epochs) ...")
            m = g.train_model(m, X, y, seed=0, epochs=epochs, lr=0.01, batch=32)
        S["nets"][v] = m.eval()
    torch.save({v: m.state_dict() for v, m in S["nets"].items()}, cache)


def run(patients):
    raws = [to_raw(p) for p in patients]
    X = S["prep"].transform(pd.DataFrame(raws)[g.FEATURES])
    risk = S["lr"].predict_proba(X)[:, 1]
    nets = {v: g.predict(m, X) for v, m in S["nets"].items()}
    out = []
    for i, r in enumerate(raws):
        # LR log-odds contribution of each column vs. the average training patient, summed per feature
        c = S["lr"].coef_[0] * (X[i] - S["base"])
        per = np.zeros(len(g.FEATURES)); np.add.at(per, S["prep"].col_feature_idx, c)
        d = detail(r)
        out.append({"risk": float(risk[i]),
                    "contributions": [{"feature": NAMES[f], "detail": d[f], "value": float(per[j])}
                                      for j, f in enumerate(g.FEATURES)],
                    "models": {v: float(p[i]) for v, p in nets.items()}})
    return out


@app.after_request
def cors(resp):
    resp.headers.update({"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Content-Type"})
    return resp


@app.route("/api/health")
def health():
    return jsonify(ok=True, models=["logistic_regression"] + list(S.get("nets", {})))


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict_route():
    if request.method == "OPTIONS":
        return "", 204
    body = request.get_json(silent=True) or {}
    patients = body.get("patients", [body] if "age" in body else [])
    if not patients or len(patients) > MAX_ROWS:
        return jsonify(error=f"Send 1 to {MAX_ROWS} patients."), 400
    try:
        return jsonify(results=run(patients))
    except (KeyError, ValueError, IndexError, TypeError) as e:
        return jsonify(error=f"Invalid patient data: {e}"), 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify(error=f"Server error: {type(e).__name__}: {e}"), 500


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/<path:name>")
def static_files(name):
    if name in ("style.css", "script.js"):
        return send_from_directory(HERE, name)
    return "Not found", 404


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.environ.get("HEART_CSV", "heart.csv"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr-only", action="store_true", help="skip the hybrid and twin networks")
    a = ap.parse_args()
    build(a.csv, a.epochs, a.layers, neural=not a.lr_only)
    print(f"[api] ready: http://127.0.0.1:{a.port}")
    app.run(host="127.0.0.1", port=a.port)
