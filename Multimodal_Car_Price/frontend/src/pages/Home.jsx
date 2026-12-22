import { Link } from "react-router-dom";
import { MODES } from "../modes.js";

export default function Home() {
  return (
    <>
      <section className="hero">
        <h1>Estimez le prix d'une voiture d'occasion</h1>
        <p>
          Une application de Deep Learning multimodal entraînée sur le dataset DVM-CAR 2.0 :
          plus de 55 000 annonces britanniques préparées avec PySpark.
        </p>
        <Link to="/estimate" className="btn primary">Commencer une estimation</Link>
      </section>

      <h2>Trois modes de prédiction</h2>
      <div className="cards">
        {MODES.map((m) => (
          <Link key={m.key} to={`/estimate?mode=${m.key}`} className="card mode-card">
            <span className="icon">{m.icon}</span>
            <h3>{m.title}</h3>
            <p>{m.desc}</p>
          </Link>
        ))}
      </div>

      <h2>Comment ça marche ?</h2>
      <ol className="steps">
        <li><b>Big Data</b> — PySpark joint les tables Ad, Image, Basic et Trim, nettoie les annonces et crée le manifest.</li>
        <li><b>Deep Learning</b> — un MLP (tabulaire), un CNN MobileNetV2 (image) et un modèle de fusion sont entraînés avec PyTorch.</li>
        <li><b>API</b> — FastAPI charge les modèles et applique le même prétraitement qu'à l'entraînement.</li>
        <li><b>Résultat</b> — le prix estimé est affiché en £ avec une fourchette indicative.</li>
      </ol>
    </>
  );
}
