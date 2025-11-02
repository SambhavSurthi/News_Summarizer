# 📰 AI News Article Summarizer

A comprehensive Streamlit-based News Article Summarization application with advanced ML features including topic detection, entity preservation, multilingual support, and more.

## ✨ Features

### 1. 🎯 Topic Detection
Automatically detects the topic of your news article from categories:
- **World** - International news
- **Sports** - Sports and athletics
- **Business** - Business and finance
- **Sci/Tech** - Science and technology
- **Politics** - Political news

### 2. 📝 Topic-Aware Summarization
The summarization style adapts based on the detected topic:
- **Politics/Business** → Formal, professional tone with longer summaries
- **Sports** → Energetic, concise summaries
- **Sci/Tech** → Informative, balanced style
- **World** → Neutral, comprehensive approach

### 3. 🔍 Entity-Preserved Summarization
Uses Named Entity Recognition (NER) to ensure important entities are preserved:
- Checks for people, places, organizations, dates
- Calculates entity overlap percentage
- Highlights missing entities if any
- Marks summaries with entity preservation score

### 4. 📏 Summary Length Control
Choose your preferred summary length:
- **Short** (1-2 lines): 20-50 tokens
- **Medium** (4-5 lines): 50-120 tokens
- **Detailed** (7-10 lines): 120-200 tokens

### 5. 👁️ Dual-View Interface
Split-screen layout for easy comparison:
- **Left**: Original article (scrollable)
- **Right**: Generated summary
- Keyword highlighting for common entities
- Word/character count display

### 6. 📊 Real-Time Summary Insights
Comprehensive statistics dashboard:
- **Reduction Ratio**: Percentage of text reduced
- **Entity Overlap**: Percentage of entities preserved
- **Sentiment Shift**: Change in sentiment polarity
- **Processing Time**: Time taken to generate summary
- Word counts and entity lists

### 7. 🌍 Multilingual Summarization
Full support for multiple languages with intelligent translation:
- **Indian Languages** (12 languages): Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu, Odia, Assamese
- **European Languages**: English, French, Spanish, German, Portuguese, Russian
- **Other Languages**: Chinese, Arabic, Japanese
- **Any-to-Any**: Input in any language, output in any language
- Automatic translation pipeline for unsupported languages
- Uses mBART-50 for supported languages and Helsinki-NLP models for Indian languages

### 8. 🔊 Text-to-Speech (TTS)
Listen to your summary:
- Integrated gTTS (Google Text-to-Speech)
- **Indian Language Support**: Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu
- Automatic fallback for unsupported languages
- Audio playback directly in the app
- Downloads as MP3 file
- Speaks in the output language automatically

### 9. 📰 Automatic Headline Generation
AI-powered headline generation:
- Generates catchy headlines from articles
- Separate from summary (optimized for brevity)
- Displays prominently at the top

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
cd NewsSummarizer
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data (if needed)
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## 🚀 Running the Application

### Start Streamlit App
```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### First Run Notes
- **Model Download**: On first run, the app will download ML models (~2-3 GB). This may take 10-15 minutes depending on your internet speed.
- **Topic Model Training**: The topic detection model trains on first use (takes ~1-2 minutes).
- **Caching**: Models are cached for faster subsequent loads.

## 📖 Usage Guide

### Basic Usage
1. **Select Languages**: Choose input and output languages from the sidebar
2. **Choose Summary Length**: Select Short, Medium, or Detailed
3. **Enable/Disable Features**: Toggle features as needed
4. **Input Article**: 
   - Paste text directly, OR
   - Upload a `.txt` or `.md` file
5. **Generate**: Click "🚀 Generate Summary"
6. **Explore Results**: View summary, insights, entities, and more

### Advanced Features

#### Topic Detection
- Automatically enabled by default
- Shows detected topic after processing
- Influences summary style

#### Entity Preservation
- Checks entities before and after summarization
- Green ✅ = Excellent (>80% overlap)
- Yellow ⚠️ = Good (60-80% overlap)
- Red ❌ = Low (<60% overlap)

#### Multilingual Mode
- Select different input/output languages
- **Full Indian Language Support**: Input in any Indian language, output in any Indian language
- Translation models automatically load for unsupported languages
- Works best with longer articles (>200 words)
- Some languages may have slower processing (translation models load on first use)

#### Text-to-Speech
- Requires internet connection
- Click the audio player to listen
- Audio file saved as `temp_summary.mp3`

## 🔧 Technical Details

### Models Used
- **Summarization**: Facebook BART-large-CNN (English) / mBART-50 (Multilingual)
- **NER**: BERT-base-NER (dslim/bert-base-NER)
- **Topic Classification**: Naive Bayes on AG News dataset
- **Sentiment**: TextBlob

### Performance
- **First Load**: ~30-60 seconds (model download)
- **Subsequent Loads**: ~5-10 seconds (cached)
- **Processing Time**: 2-10 seconds per article (depends on length)

### System Requirements
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: ~5GB for models
- **Internet**: Required for first-time model downloads

## 📁 Project Structure

```
NewsSummarizer/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── utils/
│   ├── audio_output.py            # Text-to-Speech functions
│   ├── headline_generator.py     # Headline generation
│   ├── insights.py                # Statistics and insights
│   ├── ner_checker.py             # Entity recognition
│   ├── preprocessing.py            # Text cleaning and preparation
│   ├── summarizer.py              # Summarization logic
│   ├── topic_detection.py         # Topic classification
│   ├── translator.py              # Translation functions
│   └── visualization.py            # UI helpers
└── notebooks/
    ├── Multilingual_Testing.ipynb  # Multilingual model testing
    ├── Summarization_FineTune.ipynb
    └── TopicModel_Training.ipynb
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Model Download Errors
**Problem**: Models fail to download  
**Solution**: 
- Check internet connection
- Increase timeout: `export HF_HUB_DOWNLOAD_TIMEOUT=300`
- Manually download models from HuggingFace

#### 2. Out of Memory
**Problem**: "CUDA out of memory" or system crashes  
**Solution**:
- Close other applications
- Use CPU mode (models auto-detect GPU/CPU)
- Reduce article length

#### 3. TTS Not Working
**Problem**: Audio generation fails  
**Solution**:
- Ensure internet connection (gTTS requires it)
- Check `gtts` is installed: `pip install gtts`
- Try a different language

#### 4. Topic Detection Slow
**Problem**: First topic detection takes very long  
**Solution**: 
- Normal on first run (training model)
- Subsequent runs are fast (cached)
- Reduce `sample_size` in `topic_detection.py` if needed

#### 5. Import Errors
**Problem**: Missing module errors  
**Solution**:
```bash
pip install -r requirements.txt --upgrade
```

## 🎯 Future Enhancements

Potential features to add:
- [ ] Export summaries (PDF, DOCX, TXT)
- [ ] Batch processing (multiple articles)
- [ ] Custom model fine-tuning interface
- [ ] Advanced visualization charts
- [ ] API endpoint for integration
- [ ] User authentication and history
- [ ] Custom topic categories
- [ ] Summary comparison mode

## 📝 License

This project is open source. Feel free to modify and use as needed.

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Support

For issues or questions:
- Open an issue on GitHub
- Check the troubleshooting section
- Review the code comments

## 🙏 Acknowledgments

- HuggingFace for transformer models
- Streamlit for the UI framework
- All open-source contributors

---

**Made with ❤️ using Streamlit, Transformers, and Python**
