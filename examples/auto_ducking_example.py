import numpy as np

from src.audio.auto_ducking import EnhancedAutoDucking

if __name__ == "__main__":
    # Create system
    ducking_system = EnhancedAutoDucking()

    # Create test signals
    sample_rate = 48000
    duration = 5.0
    samples = int(duration * sample_rate)

    # Dialogue (sine wave bursts)
    t = np.linspace(0, duration, samples)
    dialogue = np.zeros(samples)
    for i in range(5):
        start = int(i * sample_rate)
        end = int((i + 0.5) * sample_rate)
        dialogue[start:end] = np.sin(2 * np.pi * 440 * t[start:end])

    # Music (continuous tone)
    music = 0.5 * np.sin(2 * np.pi * 220 * t)

    # Apply enhanced ducking
    music_ducked = ducking_system.beat_aware_ducking(dialogue, music)

    print(f"✅ Enhanced audio ducking applied")
    print(f"  Original music level: {np.sqrt(np.mean(music**2)):.3f}")
    print(f"  Ducked music level: {np.sqrt(np.mean(music_ducked**2)):.3f}")
