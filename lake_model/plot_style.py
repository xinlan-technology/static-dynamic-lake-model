"""Figure style, colors and labels shared by the plotting modules, and the figure export."""

import matplotlib.pyplot as plt


# Okabe-Ito palette, distinguishable under the common color-vision deficiencies
PALETTE = {
    'orange': '#e69f00', 'sky': '#56b4e9', 'green': '#009e73',
    'blue': '#0072b2', 'vermillion': '#d55e00', 'purple': '#cc79a7', 'black': '#1a1a1a',
}
NEUTRAL = '#4c6b8a'  # prediction line and interval band

# Model key: (color, marker, legend label), in legend order
MODEL_STYLES = {
    'lstm': (PALETTE['vermillion'], 'o', 'LSTM'),
    'transformer': (PALETTE['blue'], 's', 'Transformer'),
    'cnn_lstm': (PALETTE['green'], '^', 'CNN-LSTM'),
    'attention_lstm': (PALETTE['purple'], 'D', 'Attn-LSTM'),
    'ensemble': (PALETTE['black'], '*', 'Ensemble'),
}
CANDIDATE_LABELS = {
    'uniform': 'Uniform ensemble',
    'global': 'Global ensemble',
    'depth_band': 'Depth-band ensemble',
    'depthwise': 'Depth-wise ensemble',
    'shrunk_depthwise': 'Shrunk depth-wise ensemble',
    'inverse_mse': 'Inverse-MSE ensemble',
}

FIGURE_SECTIONS = {
    'study_area': '01_study_area',
    'model_comparison': '02_model_comparison',
    'interpretability': '03_interpretability',
    'temperature_products': '04_temperature_products',
    'prediction_intervals': '05_prediction_intervals',
}


def figure_directory(root, section):
    """Return root/figures/<numbered folder of the section>; root is the run folder."""
    return root / 'figures' / FIGURE_SECTIONS[section]


# Lake attribute column: (axis label, color, log10 x axis)
LAKE_ATTRIBUTE_LABELS = {
    'Pour_lat': ('Latitude (°N)', PALETTE['blue'], False),
    'Depth_avg': ('Average depth (m)', PALETTE['green'], False),
    'Lake_area': ('Lake area (km²)', PALETTE['orange'], True),
    'Elevation': ('Elevation (m)', PALETTE['purple'], False),
    'Vol_total': ('Volume (10⁶ m³)', PALETTE['vermillion'], True),
    'Res_time': ('Residence time (days)', PALETTE['sky'], True),
}


def apply_style():
    """Set the matplotlib style shared by all figures."""
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 9,
        'font.weight': 'normal',
        'axes.labelweight': 'normal',
        'axes.edgecolor': '#3c3c3c',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': '#d9dde2',
        'grid.linewidth': 0.6,
        'xtick.color': '#3c3c3c',
        'ytick.color': '#3c3c3c',
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.edgecolor': '#d9dde2',
        'lines.linewidth': 1.6,
        'lines.markersize': 5,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,  # embed TrueType so the text stays editable
        'ps.fonttype': 42,
    })


def annotation_color(rgba):
    """Choose black or white text from the perceived luminance of the cell color."""
    red, green, blue = rgba[:3]
    return 'white' if 0.299 * red + 0.587 * green + 0.114 * blue < 0.55 else '#1a1a1a'


def close_frame(ax):
    """Restore all four spines; maps and heatmaps read better inside a full frame."""
    for spine in ax.spines.values():
        spine.set_visible(True)


def save_figure(fig, path, facecolor=None, dpi=300):
    """Save the figure as PNG and PDF, then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for extension in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(extension), dpi=dpi, bbox_inches='tight', facecolor=facecolor)
    plt.close(fig)
    print(f"Saved: {path}")
