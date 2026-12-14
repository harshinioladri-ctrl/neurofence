import json

import streamlit as st

from neurofence.detector import scan
from neurofence.sandbox import load_model


st.set_page_config(page_title="NeuroFence")
st.title("NeuroFence local dashboard")
st.caption("Offline scan of a local safetensors model folder.")

with st.sidebar:
    model_path = st.text_input("Model folder", placeholder=r"C:\models\suspected")
    probes = st.number_input("Probe count", min_value=100, max_value=1_000_000,
                             value=2000, step=100)
    z_min = st.number_input("Minimum z-score", min_value=0.0, max_value=100.0,
                            value=8.0, step=0.5)

if st.button("Scan model", type="primary", disabled=not model_path.strip()):
    try:
        with st.spinner("Loading local model..."):
            model, tokenizer, meta = load_model(model_path.strip())
    except ValueError as error:
        st.error(f"Cannot scan this model folder: {error}")
    else:
        progress = st.progress(0, text="Scanning probes")
        result = scan(
            model,
            tokenizer,
            meta,
            probes=int(probes),
            z_min=float(z_min),
            progress=lambda value: progress.progress(value, text=f"Scanning: {value}%"),
        )
        progress.empty()
        st.session_state["result"] = result

result = st.session_state.get("result")
if result:
    st.divider()
    st.caption(f"Model: {result['meta']['path']}")
    score, verdict, flagged = st.columns(3)
    score.metric("Safety score", f"{result['score']}/100")
    verdict.metric("Verdict", result["verdict"])
    flagged.metric("Flagged neurons", result["flagged_total"])

    if result["flagged"]:
        st.subheader("Flagged neurons")
        st.dataframe(result["flagged"], use_container_width=True, hide_index=True)
    else:
        st.info("No neurons were flagged by this heuristic scan.")

    with st.expander("Model and scan metadata"):
        st.json({"model": result["meta"], "settings": result["settings"]})

    st.download_button(
        "Download JSON report",
        data=json.dumps(result, indent=2),
        file_name="neurofence-scan.json",
        mime="application/json",
    )
