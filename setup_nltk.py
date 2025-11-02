"""
Setup script to download required NLTK data.
Run this once before using the application.
"""
import nltk

print("📥 Downloading NLTK data...")

try:
    nltk.download('punkt', quiet=True)
    print("✅ Downloaded 'punkt'")
except Exception as e:
    print(f"⚠️ Error downloading 'punkt': {e}")

try:
    nltk.download('stopwords', quiet=True)
    print("✅ Downloaded 'stopwords'")
except Exception as e:
    print(f"⚠️ Error downloading 'stopwords': {e}")

try:
    nltk.download('averaged_perceptron_tagger', quiet=True)
    print("✅ Downloaded 'averaged_perceptron_tagger'")
except Exception as e:
    print(f"⚠️ Error downloading 'averaged_perceptron_tagger': {e}")

print("\n✨ NLTK setup completed!")

