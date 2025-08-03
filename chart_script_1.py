import plotly.graph_objects as go
import plotly.express as px
import json

# Parse the data
data = {
  "encoder_layers": [
    {"layer": "Input", "size": "256x256", "channels": 4, "description": "RGB + Mask"},
    {"layer": "Conv1", "size": "256x256", "channels": 64, "operation": "Conv + ReLU"},
    {"layer": "Conv2", "size": "128x128", "channels": 128, "operation": "Conv + Pool"},
    {"layer": "Conv3", "size": "64x64", "channels": 256, "operation": "Conv + Pool"},
    {"layer": "Conv4", "size": "32x32", "channels": 512, "operation": "Conv + Pool"},
    {"layer": "Conv5", "size": "16x16", "channels": 512, "operation": "Conv + Pool"},
    {"layer": "Conv6", "size": "8x8", "channels": 512, "operation": "Conv + Pool"}
  ],
  "bottleneck": [
    {"layer": "Bottleneck", "size": "4x4", "channels": 512, "operation": "Conv + Attention"}
  ],
  "decoder_layers": [
    {"layer": "UpConv6", "size": "8x8", "channels": 512, "operation": "UpConv + Skip"},
    {"layer": "UpConv5", "size": "16x16", "channels": 512, "operation": "UpConv + Skip"},
    {"layer": "UpConv4", "size": "32x32", "channels": 256, "operation": "UpConv + Skip"},
    {"layer": "UpConv3", "size": "64x64", "channels": 128, "operation": "UpConv + Skip"},
    {"layer": "UpConv2", "size": "128x128", "channels": 64, "operation": "UpConv + Skip"},
    {"layer": "Output", "size": "256x256", "channels": 3, "operation": "Conv + Tanh"}
  ]
}

# Brand colors
colors = {
    'input_output': '#D2BA4C',  # Yellow for input/output
    'encoder': '#1FB8CD',       # Cyan for encoder
    'decoder': '#DB4545',       # Red for decoder
    'bottleneck': '#2E8B57',    # Green for bottleneck
    'skip': '#5D878F'           # Dark cyan for skip connections
}

# Create node positions and information
nodes = []
node_positions = {}
node_colors = []
node_texts = []

# Position encoder layers (left side, top to bottom)
for i, layer in enumerate(data["encoder_layers"]):
    x_pos = 0
    y_pos = 6 - i
    nodes.append((x_pos, y_pos))
    node_positions[layer["layer"]] = len(nodes) - 1
    
    if layer["layer"] == "Input":
        node_colors.append(colors['input_output'])
    else:
        node_colors.append(colors['encoder'])
    
    # Abbreviate text to fit 15 char limit
    size_text = layer["size"]
    if len(size_text) > 8:
        size_text = size_text.replace("x", "×")
    
    node_text = f"{layer['layer']}<br>{size_text}<br>Ch:{layer['channels']}"
    node_texts.append(node_text)

# Position bottleneck (center bottom)
bottleneck = data["bottleneck"][0]
nodes.append((2, -1))
node_positions[bottleneck["layer"]] = len(nodes) - 1
node_colors.append(colors['bottleneck'])
node_text = f"{bottleneck['layer']}<br>{bottleneck['size']}<br>Ch:{bottleneck['channels']}"
node_texts.append(node_text)

# Position decoder layers (right side, bottom to top)
for i, layer in enumerate(data["decoder_layers"]):
    x_pos = 4
    y_pos = i
    nodes.append((x_pos, y_pos))
    node_positions[layer["layer"]] = len(nodes) - 1
    
    if layer["layer"] == "Output":
        node_colors.append(colors['input_output'])
    else:
        node_colors.append(colors['decoder'])
    
    size_text = layer["size"]
    if len(size_text) > 8:
        size_text = size_text.replace("x", "×")
    
    node_text = f"{layer['layer']}<br>{size_text}<br>Ch:{layer['channels']}"
    node_texts.append(node_text)

# Create edges for main flow
edges = []
edge_colors = []

# Encoder flow
for i in range(len(data["encoder_layers"]) - 1):
    edges.append((i, i + 1))
    edge_colors.append(colors['encoder'])

# Encoder to bottleneck
edges.append((len(data["encoder_layers"]) - 1, len(data["encoder_layers"])))
edge_colors.append(colors['encoder'])

# Bottleneck to decoder
edges.append((len(data["encoder_layers"]), len(data["encoder_layers"]) + 1))
edge_colors.append(colors['decoder'])

# Decoder flow
decoder_start = len(data["encoder_layers"]) + 1
for i in range(len(data["decoder_layers"]) - 1):
    edges.append((decoder_start + i, decoder_start + i + 1))
    edge_colors.append(colors['decoder'])

# Skip connections (encoder to corresponding decoder)
skip_connections = [
    (5, decoder_start),      # Conv6 to UpConv6
    (4, decoder_start + 1),  # Conv5 to UpConv5
    (3, decoder_start + 2),  # Conv4 to UpConv4
    (2, decoder_start + 3),  # Conv3 to UpConv3
    (1, decoder_start + 4),  # Conv2 to UpConv2
]

for skip in skip_connections:
    edges.append(skip)
    edge_colors.append(colors['skip'])

# Extract x and y coordinates
x_coords = [pos[0] for pos in nodes]
y_coords = [pos[1] for pos in nodes]

# Create edge traces
edge_x = []
edge_y = []
for i, (start, end) in enumerate(edges):
    edge_x.extend([x_coords[start], x_coords[end], None])
    edge_y.extend([y_coords[start], y_coords[end], None])

# Create the figure
fig = go.Figure()

# Add edges
fig.add_trace(go.Scatter(
    x=edge_x, y=edge_y,
    mode='lines',
    line=dict(width=2, color='rgba(125,125,125,0.5)'),
    hoverinfo='none',
    showlegend=False
))

# Add nodes
fig.add_trace(go.Scatter(
    x=x_coords, y=y_coords,
    mode='markers+text',
    marker=dict(
        size=50,
        color=node_colors,
        line=dict(width=2, color='white')
    ),
    text=node_texts,
    textposition="middle center",
    textfont=dict(size=10, color='white'),
    hoverinfo='text',
    hovertext=[f"{text}<br>Click for details" for text in node_texts],
    showlegend=False
))

# Update layout
fig.update_layout(
    title="U-Net Generator Architecture",
    showlegend=False,
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    plot_bgcolor='rgba(0,0,0,0)',
    annotations=[
        dict(
            x=0, y=7,
            text="Encoder",
            showarrow=False,
            font=dict(size=14, color=colors['encoder'])
        ),
        dict(
            x=2, y=-2,
            text="Bottleneck",
            showarrow=False,
            font=dict(size=14, color=colors['bottleneck'])
        ),
        dict(
            x=4, y=7,
            text="Decoder",
            showarrow=False,
            font=dict(size=14, color=colors['decoder'])
        ),
        dict(
            x=2, y=3,
            text="Skip Connect",
            showarrow=False,
            font=dict(size=12, color=colors['skip'])
        )
    ]
)

# Save the chart
fig.write_image("unet_architecture.png")
fig.show()