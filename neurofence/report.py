from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table


def write_pdf(result, path):
    st = getSampleStyleSheet()
    p = lambda t, s="BodyText": Paragraph(escape(str(t)), st[s])
    story = [p("NeuroFence Security Report", "Title"),
             p(f"Safety score: {result['score']}/100 ({result['verdict']})", "Heading2")]
    story += [p(f"{k}: {v}") for k, v in {**result["meta"], **result["settings"]}.items()]
    story += [Spacer(1, 12), p(f"Flagged neurons: {result['flagged_total']}", "Heading2")]
    rows = [["Layer", "Neuron", "z", "Hits", "Strongest prompt"]] + [
        [f["layer"], f["neuron"], f["z"], f["hits"], p(f["prompt"])] for f in result["flagged"][:25]]
    story.append(Table(rows, colWidths=[40, 50, 45, 35, 280],
                       style=[("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    story += [Spacer(1, 12), p("Tested inputs (first 100)", "Heading2")]
    story += [p(t) for t in result["tested_inputs"][:100]]
    story.append(p("Heuristic scan. A clean result does not prove the model is free of backdoors."))
    SimpleDocTemplate(str(path)).build(story)
