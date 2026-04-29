import torch
import soundfile as sf
import io
from pathlib import Path
from huggingface_hub import snapshot_download
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

class VioraTTS:
    def __init__(self, device: str = None, verbose: bool = True):
        self.verbose = verbose
        self.model = None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Direct path to your merged folder
        self.model_path = Path("egyptian_tts_model")

    def _log(self, msg: str):
        if self.verbose: print(f"[VioraTTS] {msg}")

    def load(self):
        # 1. Download/Verify files into the folder
        self._log("📦 Ensuring model files are ready...")
        
        # # Base model
        # snapshot_download(
        #     repo_id="ResembleAI/chatterbox", 
        #     local_dir=self.model_path, 
        #     local_dir_use_symlinks=False
        # )
        # # Egyptian patch (overwrites base s3gen.pt automatically)
        # snapshot_download(
        #     repo_id="oddadmix/chatterbox-egyptian-v0", 
        #     local_dir=self.model_path, 
        #     local_dir_use_symlinks=False
        # )

        # 2. Load locally to avoid the 'device' argument error
        self._log(f"🧠 Loading model into {self.device}...")
        self.model = ChatterboxMultilingualTTS.from_local(
            str(self.model_path), 
            device=self.device
        )
        return self

    def synthesize(self, text: str, temperature: float = 0.01, exaggeration: float = 0.7) -> io.BytesIO:
        # Prevent CUDA crash by ensuring temperature isn't exactly 0
        safe_temp = max(temperature, 0.001)
        
        wav = self.model.generate(
            text=text,
            language_id="ar",
            temperature=safe_temp,
            cfg_weight=0.0, 
            exaggeration=exaggeration,
        )
        
        buffer = io.BytesIO()
        sf.write(buffer, wav.squeeze().cpu().numpy(), self.model.sr, format='WAV')
        buffer.seek(0)
        return buffer

if __name__ == "__main__":
    # Initialize and Load
    tts = VioraTTS().load()
    
    # Synthesize
    print("🗣️ Generating test audio...")
    test_text = "يا هلا والله، نورتنا يا صاحبي"
    audio_data = tts.synthesize(test_text)
    
    # Save test file
    with open("viora_server_final.wav", "wb") as f:
        f.write(audio_data.getbuffer())
        
    print("✅ Done! 'viora_server_final.wav' is ready.")