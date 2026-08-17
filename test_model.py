from utils.helpers import load_model_safely
import config

print("=" * 60)
print("Loading trained model...")
print("=" * 60)

model = load_model_safely(config.BEST_MODEL_PATH)

print("\n✅ Model loaded successfully!\n")

model.summary()