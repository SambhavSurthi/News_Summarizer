# Visualization helpers for Streamlit UI
# utils/visualization.py
import streamlit as st

def dual_view(article, summary):
    """Render original vs summary side-by-side."""
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📰 Original Article")
        st.text_area("Original", article, height=400)
    with col2:
        st.subheader("🧠 AI Summary")
        st.text_area("Summary", summary, height=400)

def display_insights(insights):
    """Display key summarization metrics."""
    st.markdown("### 📊 Summary Insights")
    st.write(f"**Reduction Ratio:** {insights['reduction_ratio']}")
    st.write(f"**Entity Overlap:** {insights['entity_overlap']}")
    st.write(f"**Sentiment Shift:** {insights['sentiment_shift']}")
    st.write(f"**Processing Time:** {insights['processing_time']}")
