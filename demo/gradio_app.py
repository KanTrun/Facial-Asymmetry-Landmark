"""
Real-time Facial Asymmetry Detection Demo - Gradio Interface

Mobile-friendly web application for neurological screening via facial landmark analysis.

Features:
- Real-time webcam processing
- Sunnybrook asymmetry scoring
- Clinical interpretation
- Mobile responsive UI

Deployment:
- Local: python demo/gradio_app.py
- Colab: See scripts/deploy_colab.ipynb
- HuggingFace Spaces: Upload demo/ folder

Performance:
- GPU (T4): ~30 FPS
- CPU: ~10-15 FPS
"""

import gradio as gr
import cv2
import numpy as np
import torch
import time
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from clinical.asymmetry_metrics import AsymmetryAnalyzer
from clinical.asymmetry_visualizer import AsymmetryVisualizer
from clinical.movement_protocol import MovementProtocol
from clinical.voluntary_movement_metrics import VoluntaryMovementAnalyzer
from clinical.clinical_interpreter import ClinicalInterpreter

# Global variables for model caching
model = None
analyzer = None
visualizer = None
protocol = None
movement_analyzer = None
clinical_interpreter = None
fps_history = []

# Protocol state
protocol_running = False
voluntary_metrics = {}


def load_models():
    """
    Load YOLO model and initialize analyzers.

    Model checkpoint should be in assets/models/yolo11n_fpn_attention_best.pt
    """
    global model, analyzer, visualizer, protocol, movement_analyzer, clinical_interpreter

    try:
        from ultralytics import YOLO

        # Check for model file
        model_path = Path(__file__).parent.parent / "assets" / "models" / "yolo11n_fpn_attention_best.pt"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {model_path}\n"
                "Please place Phase 05 FPN model (best.pt) in assets/models/ folder.\n"
                "See assets/README.md for instructions."
            )

        # Load YOLO model (PyTorch 2.6+ compatibility)
        # We need to aggressively patch torch.load to ignore weights_only argument
        # because ultralytics internally calls torch.load with weights_only=True (or default)
        # and doesn't expose a way to change it easily for older models.

        import torch

        # Method 3: The Nuclear Option
        # We will create a wrapper around torch.load that completely ignores the weights_only parameter
        # and forces it to False if it's passed, OR removes it if the underlying torch.load doesn't support it (though 2.6+ does).

        _original_load = torch.load

        def safe_load_wrapper(*args, **kwargs):
            # If the user (or library) tries to pass weights_only, we override it to False
            # This effectively disables the security check.
            if 'weights_only' in kwargs:
                kwargs['weights_only'] = False
            # If it's not present, we can optionally add it if we are sure we are on 2.6+
            # but usually defaults are fine if we don't restrict it.
            # However, since the default CHANGED to True in 2.6, we MUST explicit set it to False.
            else:
                 kwargs['weights_only'] = False

            return _original_load(*args, **kwargs)

        torch.load = safe_load_wrapper

        try:
             # Now calling YOLO will use our wrapper which forces weights_only=False
             model = YOLO(str(model_path))
        finally:
             # Restore original immediately
             torch.load = _original_load

        model.model.eval()

        # Use GPU if available
        if torch.cuda.is_available():
            model.model = model.model.cuda()
            device = "GPU (CUDA)"
        else:
            device = "CPU"

        # Initialize analyzers
        analyzer = AsymmetryAnalyzer()
        visualizer = AsymmetryVisualizer(analyzer)
        protocol = MovementProtocol(hold_duration=3.0, transition_duration=2.0)
        movement_analyzer = VoluntaryMovementAnalyzer()
        clinical_interpreter = ClinicalInterpreter()

        return f"✅ Models loaded successfully on {device}"

    except Exception as e:
        return f"❌ Error loading models: {str(e)}"


def process_frame(frame):
    """
    Process single webcam frame with voluntary movement protocol.

    Args:
        frame: RGB image from Gradio webcam (H, W, 3)
    Returns:
        annotated_frame: RGB image with overlays
        metrics_html: HTML formatted metrics
    """
    global model, analyzer, visualizer, protocol, movement_analyzer, clinical_interpreter
    global fps_history, protocol_running, voluntary_metrics

    if frame is None:
        return None, "⏸️ No frame received"

    if model is None:
        status = load_models()
        if "Error" in status:
            return frame, status

    start_time = time.time()

    try:
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        h, w = frame_bgr.shape[:2]

        # YOLO inference
        with torch.no_grad():
            results = model(frame_bgr, verbose=False)

            if len(results) == 0 or results[0].keypoints is None:
                return frame, "❌ No face detected"

            # Extract landmarks
            landmarks_norm = results[0].keypoints.xyn.cpu().numpy()
            confidences = results[0].keypoints.conf.cpu().numpy()

            if len(landmarks_norm) == 0 or len(landmarks_norm[0]) != 68:
                return frame, "❌ Invalid landmarks detected"

            landmarks_norm = landmarks_norm[0]
            confidences = confidences[0]

            # Convert normalized coords to pixels
            landmarks_pixels = landmarks_norm.copy()
            landmarks_pixels[:, 0] *= w
            landmarks_pixels[:, 1] *= h

        # Update movement protocol if running
        protocol_status = None
        if protocol_running:
            protocol_status = protocol.update(time.time(), landmarks_norm)

            # Compute voluntary metrics based on current state
            if protocol_status['state'] in ['smile', 'eye_closure', 'frown']:
                baseline = protocol.get_baseline_landmarks()
                if baseline is not None:
                    if protocol_status['state'] == 'smile':
                        voluntary_metrics['smile'] = movement_analyzer.compute_smile_asymmetry(
                            baseline, landmarks_norm)
                    elif protocol_status['state'] == 'eye_closure':
                        voluntary_metrics['eye_closure'] = movement_analyzer.compute_eye_closure_asymmetry(
                            baseline, landmarks_norm)
                    elif protocol_status['state'] == 'frown':
                        voluntary_metrics['frown'] = movement_analyzer.compute_frown_asymmetry(
                            baseline, landmarks_norm)

        # Asymmetry analysis (resting)
        metrics = analyzer.compute_all_metrics(landmarks_norm)

        # Visualization
        vis_frame = visualizer.create_full_visualization(
            frame_bgr, landmarks_pixels, metrics, confidences)

        # Add protocol overlay if running
        if protocol_running and protocol_status:
            prompt_text = protocol_status['prompt']
            progress = protocol_status['progress']

            # Draw prompt overlay (large centered text)
            cv2.putText(vis_frame, prompt_text, (w//2 - 200, h//2),
                       cv2.FONT_HERSHEY_BOLD, 1.2, (0, 255, 255), 3)

            # Draw progress bar
            bar_width = int(w * 0.8)
            bar_x = int(w * 0.1)
            bar_y = h - 60
            cv2.rectangle(vis_frame, (bar_x, bar_y),
                         (bar_x + int(bar_width * progress), bar_y + 15),
                         (0, 255, 0), -1)
            cv2.rectangle(vis_frame, (bar_x, bar_y),
                         (bar_x + bar_width, bar_y + 15),
                         (255, 255, 255), 2)
            cv2.putText(vis_frame, f"{int(progress*100)}%",
                       (bar_x + bar_width + 10, bar_y + 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        avg_fps = np.mean(fps_history)

        # Add FPS to visualization
        cv2.putText(vis_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Convert back to RGB for Gradio
        vis_frame_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

        # Format metrics as HTML
        metrics_html = generate_metrics_html(metrics, voluntary_metrics, protocol_status, avg_fps)

        return vis_frame_rgb, metrics_html

    except Exception as e:
        return frame, f"❌ Error processing frame: {str(e)}"


def generate_metrics_html(resting_metrics, voluntary_metrics, protocol_status, avg_fps):
    """Generate HTML for metrics display."""
    interp = analyzer.get_clinical_interpretation(resting_metrics['sunnybrook_resting'])

    html = f"""
    <div style="font-family: Arial, sans-serif; padding: 20px; background: #f5f5f5; border-radius: 10px;">
        <h3 style="color: #333; margin-bottom: 15px;">📊 Asymmetry Analysis</h3>

        <!-- Resting Metrics -->
        <div style="background: white; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
            <h4 style="color: #555; margin-bottom: 10px;">Resting Symmetry</h4>
            <p style="font-size: 18px; color: #666; margin: 5px 0;">
                {resting_metrics['sunnybrook_resting']:.1f}/20 Sunnybrook
            </p>
            <p style="font-size: 14px; color: #999;">
                Eye: {resting_metrics['eye_asymmetry']:.3f} |
                Mouth: {resting_metrics['mouth_asymmetry']:.3f} |
                Brow: {resting_metrics['brow_asymmetry']:.3f}
            </p>
        </div>

        <!-- Voluntary Movement Metrics -->
        <div style="background: white; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
            <h4 style="color: #555; margin-bottom: 10px;">Voluntary Movements</h4>
    """

    # Smile metrics
    if 'smile' in voluntary_metrics:
        smile = voluntary_metrics['smile']
        html += f"""
            <div style="margin-bottom: 10px; padding: 10px; background: #f9f9f9; border-radius: 5px;">
                <p style="margin: 2px 0; font-weight: bold;">😊 Smile</p>
                <p style="margin: 2px 0; font-size: 14px;">
                    Asymmetry: {smile['asymmetry_ratio']:.3f} ({smile['severity'].upper()})
                </p>
                <p style="margin: 2px 0; font-size: 12px; color: #666;">
                    L: {smile['left_elevation']:.3f} | R: {smile['right_elevation']:.3f} |
                    Affected: {smile['affected_side']}
                </p>
            </div>
        """

    # Eye closure metrics
    if 'eye_closure' in voluntary_metrics:
        eye = voluntary_metrics['eye_closure']
        html += f"""
            <div style="margin-bottom: 10px; padding: 10px; background: #f9f9f9; border-radius: 5px;">
                <p style="margin: 2px 0; font-weight: bold;">👁️ Eye Closure</p>
                <p style="margin: 2px 0; font-size: 14px;">
                    Asymmetry: {eye['asymmetry_ratio']:.3f} ({eye['severity'].upper()})
                </p>
                <p style="margin: 2px 0; font-size: 12px; color: #666;">
                    L: {eye['left_closure_amount']:.3f} | R: {eye['right_closure_amount']:.3f} |
                    Affected: {eye['affected_side']}
                </p>
            </div>
        """

    # Frown metrics
    if 'frown' in voluntary_metrics:
        frown = voluntary_metrics['frown']
        html += f"""
            <div style="margin-bottom: 10px; padding: 10px; background: #f9f9f9; border-radius: 5px;">
                <p style="margin: 2px 0; font-weight: bold;">🤨 Frown</p>
                <p style="margin: 2px 0; font-size: 14px;">
                    Asymmetry: {frown['asymmetry_ratio']:.3f} ({frown['severity'].upper()})
                </p>
                <p style="margin: 2px 0; font-size: 12px; color: #666;">
                    L: {frown['left_depression']:.3f} | R: {frown['right_depression']:.3f} |
                    Affected: {frown['affected_side']}
                </p>
            </div>
        """

    if not voluntary_metrics:
        html += "<p style='color: #999; font-size: 14px;'>Click 'Start Assessment' to begin</p>"

    html += "</div>"

    # Clinical Interpretation
    html += f"""
        <div style="background: {interp['color']}; padding: 15px; border-radius: 8px; color: white;">
            <h4 style="margin-bottom: 10px;">Clinical Interpretation</h4>
            <p style="font-size: 18px; font-weight: bold; margin: 5px 0;">{interp['severity']}</p>
            <p style="margin: 5px 0;">{interp['recommendation']}</p>
        </div>

        <div style="background: white; padding: 15px; border-radius: 8px; margin-top: 15px;">
            <p style="font-size: 12px; color: #999; margin: 0;">
                ⚡ Performance: {avg_fps:.1f} FPS | ⚠️ Research Prototype - Not for Clinical Use
            </p>
        </div>
    </div>
    """

    return html


def create_demo():
    """
    Create Gradio interface with voluntary movement protocol.
    """
    global protocol_running, voluntary_metrics

    def start_protocol():
        """Start movement protocol."""
        global protocol_running, voluntary_metrics
        protocol_running = True
        voluntary_metrics = {}
        protocol.start()
        return "🚀 Protocol started! Follow on-screen prompts."

    def reset_protocol():
        """Reset movement protocol."""
        global protocol_running, voluntary_metrics
        protocol_running = False
        voluntary_metrics = {}
        protocol.reset()
        return "🔄 Protocol reset. Click 'Start Assessment' to begin again."

    with gr.Blocks(title="Facial Asymmetry Detection") as demo:
        gr.Markdown(
            """
            # 🧠 Real-time Neurological Facial Asymmetry Detection

            This application uses AI-powered facial landmark detection to analyze facial symmetry
            in real-time, including both resting and voluntary movement asymmetry based on the
            Sunnybrook Facial Grading System.

            **Instructions:**
            1. Allow camera access when prompted
            2. Click 'Start Assessment' to begin guided movement protocol
            3. Follow on-screen prompts (relax, smile, close eyes, frown)
            4. View comprehensive asymmetry analysis

            **Note:** This is a research prototype and should NOT be used for clinical diagnosis.
            """
        )

        # Control buttons
        with gr.Row():
            start_btn = gr.Button("🚀 Start Assessment", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 Reset", variant="secondary", size="lg")

        # Status display
        status_box = gr.Textbox(
            label="Protocol Status",
            value="Click 'Start Assessment' to begin voluntary movement protocol",
            interactive=False
        )

        with gr.Row():
            with gr.Column(scale=2):
                webcam = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    label="Live Webcam Feed"
                )

            with gr.Column(scale=1):
                metrics_display = gr.HTML(
                    value="<p style='text-align: center; color: #999;'>Waiting for camera...</p>",
                    label="Asymmetry Metrics"
                )

        gr.Markdown(
            """
            ---
            ### 📖 Clinical Guidelines

            **Resting Symmetry (Sunnybrook Scoring):**
            - **15-20 points**: Excellent symmetry (normal)
            - **10-15 points**: Mild asymmetry (monitor)
            - **5-10 points**: Moderate asymmetry (refer to specialist)
            - **0-5 points**: Severe asymmetry (urgent referral)

            **Voluntary Movement Asymmetry:**
            - **Normal**: <5% asymmetry
            - **Mild**: 5-10% asymmetry
            - **Moderate**: 10-20% asymmetry
            - **Severe**: >20% asymmetry

            **Movement Protocol:**
            1. **Resting** (3s): Neutral face for baseline capture
            2. **Smile** (3s): Maximum smile showing teeth
            3. **Eye Closure** (3s): Close both eyes tightly
            4. **Frown** (3s): Lower eyebrows and furrow brow

            **Color Coding:**
            - 🟢 Green = Symmetric
            - 🟡 Yellow = Mild asymmetry
            - 🟠 Orange = Moderate asymmetry
            - 🔴 Red = Severe asymmetry

            ---
            **Model:** Phase 05 FPN (YOLO11n) | **Validation:** Correlation 0.998, Mean 15.80±3.53/20

            **References:**
            - Ross et al. (1996) - Sunnybrook Facial Grading System
            - Phase 07 Validation Report (2026-02-15)
            """
        )

        # Button callbacks
        start_btn.click(fn=start_protocol, outputs=status_box)
        reset_btn.click(fn=reset_protocol, outputs=status_box)

        # Stream processing
        webcam.stream(
            fn=process_frame,
            inputs=[webcam],
            outputs=[webcam, metrics_display],
            show_progress="hidden"
        )

    return demo


if __name__ == "__main__":
    # Pre-load models
    print("Loading models...")
    status = load_models()
    print(status)

    # Create and launch demo
    demo = create_demo()

    # Launch configuration
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft()  # Moved theme here for Gradio 6.0
    )
