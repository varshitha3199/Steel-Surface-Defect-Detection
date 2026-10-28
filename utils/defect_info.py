"""
Steel Defect Information and Metadata for the NEU Surface Defect Database.
Contains defect characteristics, causes, severity levels, and UI styling metadata.
"""

DEFECT_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted surface",
    "Rolled-in scale",
    "Scratches"
]

DEFECT_CODE_MAP = {
    "Cr": "Crazing",
    "In": "Inclusion",
    "Pa": "Patches",
    "PS": "Pitted surface",
    "RS": "Rolled-in scale",
    "Sc": "Scratches"
}

DEFECT_METADATA = {
    "Crazing": {
        "code": "Cr",
        "badge_color": "#f59e0b",  # Amber
        "border_color": "#fbbf24",
        "contour_rgb": (245, 158, 11),
        "severity": "Moderate",
        "icon": "🕸️",
        "description": "A fine, web-like network of microscopic surface cracks appearing like crazed glaze on ceramic.",
        "causes": [
            "Excessive thermal cycling and rapid cooling during hot rolling",
            "High tensile surface stresses during ingot cooling",
            "Surface embrittlement due to trace element segregation (e.g., copper/tin)"
        ],
        "effects": "Degrades fatigue life and promotes stress-corrosion cracking.",
        "mitigation": "Optimize roller cooling rates and monitor billet preheating temperatures."
    },
    "Inclusion": {
        "code": "In",
        "badge_color": "#ef4444",  # Red
        "border_color": "#f87171",
        "contour_rgb": (239, 68, 68),
        "severity": "Critical",
        "icon": "🛑",
        "description": "Non-metallic particles (oxides, sulfides, silicates) embedded in the steel matrix.",
        "causes": [
            "Deoxidation products not completely separated in ladle metallurgy",
            "Erosion of ladle/tundish refractory linings during continuous casting",
            "Slag entrapment in the mold during pouring"
        ],
        "effects": "Acts as high-stress concentration points triggering premature brittle fracture.",
        "mitigation": "Improve tundish flow control, use argon bubbling, and filter molten steel."
    },
    "Patches": {
        "code": "Pa",
        "badge_color": "#8b5cf6",  # Purple
        "border_color": "#a78bfa",
        "contour_rgb": (139, 92, 246),
        "severity": "Moderate",
        "icon": "🩹",
        "description": "Irregular, localized flaky layers or oxidized surface spots showing distinct texture contrast.",
        "causes": [
            "Non-uniform slab reheating causing localized excessive oxidation",
            "Roller surface spalling or material pickup transferred to the strip",
            "Localized uneven descaling pressure leaving adherent scale patches"
        ],
        "effects": "Impairs subsequent coating adhesion, cold forming, and visual finish.",
        "mitigation": "Calibrate high-pressure descaler nozzles and inspect roll surfaces routinely."
    },
    "Pitted surface": {
        "code": "PS",
        "badge_color": "#06b6d4",  # Cyan
        "border_color": "#22d3ee",
        "contour_rgb": (6, 182, 212),
        "severity": "High",
        "icon": "🕳️",
        "description": "Shallow cavities, craters, or rough porous depressions distributed across the steel plate.",
        "causes": [
            "Acid over-pickling dissolving steel beneath broken scale layers",
            "Impression of loose scale rolled into the sheet and later knocked loose",
            "Localized atmospheric or chemical pitting corrosion during storage"
        ],
        "effects": "Severely weakens localized cross-sectional thickness and surface roughness tolerance.",
        "mitigation": "Control pickling bath concentration/inhibitor and maintain dry storage atmospheres."
    },
    "Rolled-in scale": {
        "code": "RS",
        "badge_color": "#f97316",  # Orange
        "border_color": "#fb923c",
        "contour_rgb": (249, 115, 22),
        "severity": "High",
        "icon": "🔥",
        "description": "Hard iron oxide mill scale mechanically pressed into the steel matrix during rolling passes.",
        "causes": [
            "Ineffective primary or secondary hydraulic descaling prior to rolling",
            "High furnace residence time generating excessively thick primary oxide scale",
            "Roller wear trapping dislodged scale particles against the steel strip"
        ],
        "effects": "Creates irregular dark blemishes, micro-voids, and abrasive wear points.",
        "mitigation": "Ensure continuous minimum 150-200 bar water pressure at descaling headers."
    },
    "Scratches": {
        "code": "Sc",
        "badge_color": "#10b981",  # Emerald Green
        "border_color": "#34d399",
        "contour_rgb": (16, 185, 129),
        "severity": "Low - Moderate",
        "icon": "⚡",
        "description": "Continuous or interrupted linear abrasions, grooves, or furrows running along or across rolling.",
        "causes": [
            "Frictional contact with damaged entry/exit guide tables or side guards",
            "Foreign metallic burrs on transfer roll tables or coiler mandrels",
            "Improper handling, skidding, or rubbing during crane transportation"
        ],
        "effects": "Damages aesthetic quality and initiates stress raisers under transverse load.",
        "mitigation": "Regularly polish guides, replace worn roller bearings, and ensure nylon slings for handling."
    }
}
