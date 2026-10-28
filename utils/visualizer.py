"""
Visualization Utilities for Steel Defect Analysis.
Provides:
- Altair class-wise probability breakdown charts.
- Defect diagnostic cards & severity gauges.
- Defect metrics formatting.
"""

import altair as alt
import pandas as pd
from utils.defect_info import DEFECT_CLASSES, DEFECT_METADATA

def create_class_scores_chart(probabilities, predicted_class):
    """
    Creates a styled horizontal Altair bar chart displaying the confidence scores
    for all 6 steel defect categories.
    """
    data = []
    for cls_name, prob in zip(DEFECT_CLASSES, probabilities):
        meta = DEFECT_METADATA.get(cls_name, {})
        data.append({
            "Defect Category": cls_name,
            "Confidence (%)": round(float(prob) * 100, 2),
            "Raw Score": float(prob),
            "Color": meta.get("badge_color", "#38bdf8"),
            "Is Predicted": cls_name == predicted_class
        })

    df = pd.DataFrame(data)

    bars = alt.Chart(df).mark_bar(
        cornerRadiusTopRight=6,
        cornerRadiusBottomRight=6,
        height=24
    ).encode(
        x=alt.X(
            "Confidence (%):Q",
            scale=alt.Scale(domain=[0, 100]),
            axis=alt.Axis(
                title="Confidence (%)",
                grid=True,
                gridColor="#1e293b",
                titleColor="#94a3b8",
                labelColor="#94a3b8"
            )
        ),
        y=alt.Y(
            "Defect Category:N",
            sort=DEFECT_CLASSES,
            axis=alt.Axis(
                title="",
                labelColor="#f1f5f9",
                labelFontSize=13,
                tickSize=0
            )
        ),
        color=alt.Color(
            "Color:N",
            scale=None,
            legend=None
        ),
        tooltip=[
            alt.Tooltip("Defect Category:N", title="Defect Class"),
            alt.Tooltip("Confidence (%):Q", title="Probability", format=".2f")
        ]
    )

    text = bars.mark_text(
        align="left",
        baseline="middle",
        dx=8,
        color="#f1f5f9",
        fontSize=12,
        fontWeight=600
    ).encode(
        text=alt.Text("Confidence (%):Q", format=".1f")
    )

    chart = (bars + text).properties(
        height=220,
        background="transparent"
    ).configure_view(
        strokeWidth=0
    )

    return chart
