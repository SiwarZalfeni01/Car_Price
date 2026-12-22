import { useEffect, useRef, useState } from "react";
import { getMetadata, predict } from "./api.js";
import { MODE_LABEL, gbp } from "./modes.js";
import FeatureForm, { EMPTY_FEATURES, LABELS } from "./components/FeatureForm.jsx";
import ImageUpload from "./components/ImageUpload.jsx";

const REQUIRED = ["Brand", "Model", "Registration_Year", "Mileage"];

/** Choose the model from what the user filled in. */
function detectMode(file, features) {
  const anyFeature = Object.values(features).some((v) => v !== "");
  if (file && anyFeature) return "multimodal";
  if (file) return "image";
  if (anyFeature) return "tabular";
  return null;
}

export default function App() {
  const [meta, setMeta] = useState(null);
  const [apiDown, setApiDown] = useState(false);
  const [features, setFeatures] = useState(EMPTY_FEATURES);
  const [file, setFile] = useState(null);
  const [errors, setErrors] = useState([]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const formRef = useRef(null);
  const resultRef = useRef(null);

  useEffect(() => {
    getMetadata().then(setMeta).catch(() => setApiDown(true));
  }, []);

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [result]);

  const mode = detectMode(file, features);
  const goToForm = () => formRef.current?.scrollIntoView({ behavior: "smooth" });

  const submit = async (e) => {
    e.preventDefault();
    const errs = [];
    if (!mode) errs.push("Ajoutez une photo ou remplissez les informations du véhicule (ou les deux).");
    if (mode === "tabular" || mode === "multimodal") {
      const missing = REQUIRED.filter((k) => features[k] === "").map((k) => LABELS[k].toLowerCase());
      if (missing.length) errs.push(`Pour utiliser les informations, complétez : ${missing.join(", ")}.`);
    }
    setErrors(errs);
    if (errs.length) return;

    // Fall back to an available model if the preferred one is not trained yet
    let used = mode;
    const available = meta?.available_modes;
    if (available && !available.includes(used) && used === "multimodal") {
      used = available.includes("tabular") ? "tabular" : "image";
    }

    const clean = Object.fromEntries(Object.entries(features).map(([k, v]) => [k, v === "" ? null : v]));
    setLoading(true);
    try {
      const res = await predict(used, clean, file);
      setResult({ ...res, used, features: used === "image" ? null : clean, fileName: used === "tabular" ? null : file?.name });
    } catch (err) {
      setErrors(err.errors ?? [err.message || "Le service d'estimation ne répond pas."]);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFeatures(EMPTY_FEATURES);
    setFile(null);
    setResult(null);
    setErrors([]);
    goToForm();
  };

  return (
    <>
      <header className="hero">
        <div className="hero-photo" aria-hidden="true" />
        <nav className="nav">
          <span className="logo">Auto<b>Value</b></span>
          <button className="nav-cta" onClick={goToForm}>Estimer ma voiture</button>
        </nav>
        <div className="hero-content">
          <span className="eyebrow">Bienvenue sur AutoValue</span>
          <h1>Combien vaut<br />votre voiture&nbsp;?</h1>
          <p>
            Une photo, quelques informations, ou les deux&nbsp;: obtenez en quelques secondes
            une estimation du prix de votre voiture d'occasion.
          </p>
          <div className="hero-actions">
            <button className="btn primary big" onClick={goToForm}>Estimer ma voiture</button>
            <button className="btn ghost big" onClick={goToForm}>Ajouter une photo</button>
          </div>
          <ul className="perks">
            <li><b>55 000+</b><span>annonces analysées</span></li>
            <li><b>2 s</b><span>pour une estimation</span></li>
            <li><b>100 %</b><span>gratuit</span></li>
          </ul>
        </div>
        <button className="scroll-hint" onClick={goToForm} aria-label="Aller au formulaire">⌄</button>
      </header>

      <main>
        <section ref={formRef} className="form-section" id="estimer">
          <div className="section-head">
            <h2>Estimez votre voiture</h2>
            <p>Remplissez ce que vous voulez&nbsp;: la photo, les informations, ou les deux pour un résultat plus précis.</p>
          </div>

          {apiDown && <div className="alert">Le service d'estimation est indisponible pour le moment.</div>}

          <form onSubmit={submit} className="estimate-card">
            <div className="estimate-grid">
              <div className="block">
                <h3><span className="num">1</span> Photo du véhicule</h3>
                <ImageUpload file={file} onChange={setFile} onError={(m) => setErrors(m ? [m] : [])} />
              </div>
              <div className="block">
                <h3><span className="num">2</span> Informations du véhicule</h3>
                <FeatureForm meta={meta} values={features} onChange={setFeatures} />
              </div>
            </div>

            {errors.length > 0 && (
              <div className="alert" role="alert">
                <ul>{errors.map((e) => <li key={e}>{e}</li>)}</ul>
              </div>
            )}

            <div className="submit-row">
              <span className="mode-hint">
                {mode ? <>Estimation à partir de <b>{MODE_LABEL[mode]}</b></> : "Ajoutez une photo ou des informations pour commencer"}
              </span>
              <button className="btn primary big" type="submit" disabled={loading}>
                {loading ? "Estimation en cours…" : "Estimer le prix"}
              </button>
            </div>
          </form>
        </section>

        {result && (
          <section ref={resultRef} className="result-section">
            <div className="result-card">
              <span className="eyebrow dark">Prix estimé</span>
              <div className="price">{gbp(result.price)}</div>
              {result.range && (
                <p className="range">Entre {gbp(result.range[0])} et {gbp(result.range[1])}</p>
              )}
              <span className="pill">Basé sur {MODE_LABEL[result.used]}</span>

              {(result.fileName || result.features) && (
                <table className="summary">
                  <tbody>
                    {result.fileName && <tr><th>Photo</th><td>{result.fileName}</td></tr>}
                    {result.features &&
                      Object.entries(result.features)
                        .filter(([, v]) => v !== null)
                        .map(([k, v]) => <tr key={k}><th>{LABELS[k] ?? k}</th><td>{v}</td></tr>)}
                  </tbody>
                </table>
              )}
              <button className="btn" onClick={reset}>Nouvelle estimation</button>
            </div>
          </section>
        )}
      </main>

      <footer>Prix estimés en livres sterling (£), d'après le marché britannique de l'occasion.</footer>
    </>
  );
}
