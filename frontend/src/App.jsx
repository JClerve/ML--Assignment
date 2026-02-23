import { useEffect, useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const FIELD_ORDER = [
  "age",
  "study_stream",
  "first_subject",
  "first_subject_result",
  "second_subject",
  "second_subject_result",
  "third_subject",
  "third_subject_result",
  "common_general_test_result",
  "general_english_result",
  "gender",
  "syllabus_type",
];

const FALLBACK_LABELS = {
  age: "Age",
  study_stream: "Study Stream",
  first_subject: "First Subject",
  first_subject_result: "First Subject Result",
  second_subject: "Second Subject",
  second_subject_result: "Second Subject Result",
  third_subject: "Third Subject",
  third_subject_result: "Third Subject Result",
  common_general_test_result: "Common General Test Result",
  general_english_result: "General English Result",
  gender: "Gender",
  syllabus_type: "Syllabus Type",
};

function App() {
  const [metadata, setMetadata] = useState(null);
  const [loadingMetadata, setLoadingMetadata] = useState(true);
  const [metadataError, setMetadataError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [result, setResult] = useState(null);
  const [submitError, setSubmitError] = useState("");

  const [formState, setFormState] = useState({
    age: "",
    study_stream: "",
    first_subject: "",
    first_subject_result: "",
    second_subject: "",
    second_subject_result: "",
    third_subject: "",
    third_subject_result: "",
    common_general_test_result: "",
    general_english_result: "",
    gender: "",
    syllabus_type: "new",
  });

  useEffect(() => {
    async function loadMetadata() {
      setLoadingMetadata(true);
      setMetadataError("");
      try {
        const response = await fetch(`${API_BASE_URL}/metadata`);
        if (!response.ok) {
          throw new Error(`Metadata request failed (${response.status})`);
        }
        const payload = await response.json();
        setMetadata(payload);
        setFormState((previous) => ({
          ...previous,
          study_stream: payload.options.study_stream?.[0] ?? "",
          first_subject: payload.options.first_subject?.[0] ?? "",
          first_subject_result: payload.options.first_subject_result?.[0] ?? "",
          second_subject: payload.options.second_subject?.[0] ?? "",
          second_subject_result: payload.options.second_subject_result?.[0] ?? "",
          third_subject: payload.options.third_subject?.[0] ?? "",
          third_subject_result: payload.options.third_subject_result?.[0] ?? "",
          common_general_test_result:
            payload.options.common_general_test_result?.[0] ?? "",
          general_english_result: payload.options.general_english_result?.[0] ?? "",
          gender: payload.options.gender?.[0] ?? "",
        }));
      } catch (error) {
        setMetadataError(error.message || "Failed to load metadata.");
      } finally {
        setLoadingMetadata(false);
      }
    }

    loadMetadata();
  }, []);

  const labels = useMemo(() => metadata?.labels || FALLBACK_LABELS, [metadata]);

  const onInputChange = (event) => {
    const { name, value } = event.target;
    setFormState((previous) => ({ ...previous, [name]: value }));
  };

  const onSubmit = async (event) => {
    event.preventDefault();
    setIsSubmitting(true);
    setSubmitError("");
    setResult(null);

    try {
      const payload = {
        ...formState,
        age: Number(formState.age),
      };

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const body = await response.json();
      if (!response.ok) {
        const detail = typeof body.detail === "string" ? body.detail : "Prediction failed.";
        throw new Error(detail);
      }
      setResult(body.predicted_z_score);
    } catch (error) {
      setSubmitError(error.message || "Prediction failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  if (loadingMetadata) {
    return (
      <div className="page">
        <div className="card">
          <h1>Z-Score Predictor</h1>
          <p>Loading model metadata...</p>
        </div>
      </div>
    );
  }

  if (metadataError) {
    return (
      <div className="page">
        <div className="card">
          <h1>Z-Score Predictor</h1>
          <p className="error">{metadataError}</p>
          <p>Check backend API availability at {API_BASE_URL}.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="page">
      <main className="card">
        <header className="header">
          <h1>Z-Score Predictor</h1>
          <p>Enter all parameters in full form to get the predicted Z-score.</p>
        </header>

        <form className="form-grid" onSubmit={onSubmit}>
          {FIELD_ORDER.map((fieldName) => {
            const isAge = fieldName === "age";
            const isSearchableSubject =
              fieldName === "first_subject" || fieldName === "second_subject";
            const options = metadata?.options?.[fieldName] ?? [];
            return (
              <label className="field" key={fieldName}>
                <span>{labels[fieldName] || FALLBACK_LABELS[fieldName]}</span>
                {isAge ? (
                  <input
                    name="age"
                    type="number"
                    min="0"
                    step="1"
                    value={formState.age}
                    onChange={onInputChange}
                    placeholder="Enter age in years"
                    required
                  />
                ) : isSearchableSubject ? (
                  <>
                    <input
                      name={fieldName}
                      list={`${fieldName}_list`}
                      value={formState[fieldName]}
                      onChange={onInputChange}
                      placeholder={`Type or select ${labels[fieldName] || FALLBACK_LABELS[fieldName]}`}
                      required
                    />
                    <datalist id={`${fieldName}_list`}>
                      {options.map((option) => (
                        <option key={option} value={option} />
                      ))}
                    </datalist>
                  </>
                ) : (
                  <select
                    name={fieldName}
                    value={formState[fieldName]}
                    onChange={onInputChange}
                    required
                  >
                    {options.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </select>
                )}
              </label>
            );
          })}

          <button type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Predicting..." : "Predict Z-Score"}
          </button>
        </form>

        {submitError && <p className="error">{submitError}</p>}
        {result !== null && (
          <section className="result">
            <h2>Prediction Result</h2>
            <p>{result.toFixed(4)}</p>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
