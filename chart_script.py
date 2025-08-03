import plotly.graph_objects as go
import numpy as np

# Load the pipeline data with better abbreviated descriptions
data = {
  "pipeline_stages": [
    {"stage": "Input", "description": "Occluded Face", "type": "input"},
    {"stage": "Face Detection", "description": "Detect & Align", "type": "process"},
    {"stage": "Mask Gen", "description": "Synth Occlusion", "type": "process"},
    {"stage": "Generator", "description": "U-Net Enc-Dec", "type": "model"},
    {"stage": "Discriminator", "description": "Global+Local", "type": "model"},
    {"stage": "GAN Training", "description": "Combined Loss", "type": "process"},
    {"stage": "Output", "description": "Recon Face", "type": "output"},
    {"stage": "Evaluation", "description": "PSNR/SSIM", "type": "evaluation"}
  ]
}

# Define positions for clean horizontal flow
positions = {
    "Input": (1, 3),
    "Face Detection": (3, 3),
    "Mask Gen": (5, 4),
    "Generator": (5, 2),
    "Discriminator": (7, 1),
    "GAN Training": (7, 3),
    "Output": (9, 3),
    "Evaluation": (11, 3)
}

# Define connections
connections = [
    ("Input", "Face Detection"),
    ("Face Detection", "Mask Gen"),
    ("Face Detection", "Generator"),
    ("Mask Gen", "Generator"),
    ("Generator", "GAN Training"),
    ("Discriminator", "GAN Training"),
    ("GAN Training", "Output"),
    ("Output", "Evaluation")
]

# Color mapping
type_colors = {
    "input": "#1FB8CD",
    "process": "#DB4545", 
    "model": "#2E8B57",
    "output": "#5D878F",
    "evaluation": "#D2BA4C"
}

# Create figure
fig = go.Figure()

# Add connection lines with cleaner arrows
for from_stage, to_stage in connections:
    x0, y0 = positions[from_stage]
    x1, y1 = positions[to_stage]
    
    # Add main line
    fig.add_trace(go.Scatter(
        x=[x0, x1],
        y=[y0, y1],
        mode='lines',
        line=dict(color='#666666', width=2),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Calculate arrow position (90% along the line)
    arrow_x = x0 + 0.9 * (x1 - x0)
    arrow_y = y0 + 0.9 * (y1 - y0)
    
    # Calculate arrow direction
    dx = x1 - x0
    dy = y1 - y0
    length = np.sqrt(dx**2 + dy**2)
    
    if length > 0:
        dx_norm = dx / length
        dy_norm = dy / length
        
        # Arrow head
        arrow_size = 0.1
        
        fig.add_trace(go.Scatter(
            x=[arrow_x - arrow_size * dx_norm + arrow_size * dy_norm * 0.6,
               arrow_x,
               arrow_x - arrow_size * dx_norm - arrow_size * dy_norm * 0.6],
            y=[arrow_y - arrow_size * dy_norm - arrow_size * dx_norm * 0.6,
               arrow_y,
               arrow_y - arrow_size * dy_norm + arrow_size * dx_norm * 0.6],
            mode='lines',
            line=dict(color='#666666', width=2),
            fill='toself',
            fillcolor='#666666',
            showlegend=False,
            hoverinfo='skip'
        ))

# Add rectangles and text for each stage
legend_added = set()
for stage_info in data["pipeline_stages"]:
    stage = stage_info["stage"]
    desc = stage_info["description"]
    stage_type = stage_info["type"]
    
    x, y = positions[stage]
    
    # Rectangle dimensions
    width = 1.4
    height = 0.8
    
    # Add rectangle shape
    fig.add_shape(
        type="rect",
        x0=x - width/2,
        y0=y - height/2,
        x1=x + width/2,
        y1=y + height/2,
        fillcolor=type_colors[stage_type],
        line=dict(color="white", width=2),
    )
    
    # Add stage name text (larger, bold)
    fig.add_trace(go.Scatter(
        x=[x],
        y=[y + 0.15],
        mode='text',
        text=[stage],
        textfont=dict(size=12, color='white', family="Arial Black"),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Add description text (smaller)
    fig.add_trace(go.Scatter(
        x=[x],
        y=[y - 0.15],
        mode='text',
        text=[desc],
        textfont=dict(size=10, color='white'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Add invisible marker for legend (only once per type)
    if stage_type not in legend_added:
        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode='markers',
            marker=dict(size=0, color=type_colors[stage_type]),
            name=stage_type.title(),
            showlegend=True,
            hovertemplate=f'<b>{stage}</b><br>{desc}<extra></extra>'
        ))
        legend_added.add(stage_type)
    else:
        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode='markers',
            marker=dict(size=0, color=type_colors[stage_type]),
            showlegend=False,
            hovertemplate=f'<b>{stage}</b><br>{desc}<extra></extra>'
        ))

# Update layout
fig.update_layout(
    title="Face Occlusion Reconstruction Pipeline",
    xaxis=dict(
        showgrid=False,
        showticklabels=False,
        zeroline=False,
        range=[0, 12]
    ),
    yaxis=dict(
        showgrid=False,
        showticklabels=False,
        zeroline=False,
        range=[0, 5]
    ),
    plot_bgcolor='white',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.05,
        xanchor='center',
        x=0.5
    )
)

# Save the chart
fig.write_image("face_reconstruction_pipeline.png")