import { Link, useLocation } from "react-router-dom";
import { gbp, modeTitle } from "../modes.js";

const LABELS = {
  Brand: "Marque", Model: "Modèle", Registration_Year: "Année", Mileage: "Kilométrage (miles)",
  Fuel_Type: "Carburant", Engine_Size: "Cylindrée (L)", Body_Type: "Carrosserie", Gearbox: "Boîte",
  Door_num: "Portes", Seat_num: "Sièges",
};

export default function Result() {
  const { state } = useLocation();
  if (!state?.result) {
    return (
      <div className="panel center">
        <p>Aucune estimation à afficher.</p>
        <Link to="/estimate" className="btn primary">Faire une estimation</Link>
      </div>
    );
  }
  const { result, mode, features, fileName } = state;
  const rows = features ? Object.entries(features).filter(([, v]) => v !== null && v !== "") : [];

  return (
    <div className="result">
      <section className="panel price-panel">
        <span className="muted">Prix estimé</span>
        <div className="price">{gbp(result.price)}</div>
        {result.range && (
          <p className="muted">
            Fourchette indicative : {gbp(result.range[0])} – {gbp(result.range[1])}
            {" "}(erreur typique ≈ {result.typical_error_pct} % sur la validation)
          </p>
        )}
        <span className="badge mode">{modeTitle(mode)}</span>
      </section>

      <section className="panel">
        <h2>Informations fournies</h2>
        <table className="summary">
          <tbody>
            {fileName && <tr><th>Image</th><td>{fileName}</td></tr>}
            {rows.map(([k, v]) => <tr key={k}><th>{LABELS[k] ?? k}</th><td>{v}</td></tr>)}
          </tbody>
        </table>
        <p className="muted small">
          Estimation basée sur le marché britannique (DVM-CAR, annonces 2018–2021). Elle ne reflète pas le marché tunisien.
        </p>
      </section>
      <div className="actions">
        <Link to={`/estimate?mode=${mode}`} className="btn primary">Nouvelle estimation</Link>
        <Link to="/" className="btn">Accueil</Link>
      </div>
    </div>
  );
}
