# Progressive Web App configuration
import streamlit as st

def add_pwa_support():
    """Add PWA manifest and service worker"""
    
    # PWA Manifest
    manifest = {
        "name": "Aarogya Sahayak AI",
        "short_name": "AarogyaAI",
        "description": "AI-Driven Public Health Chatbot",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#667eea",
        "theme_color": "#667eea",
        "icons": [
            {
                "src": "/static/icon-192.png",
                "sizes": "192x192",
                "type": "image/png"
            }
        ]
    }
    
    st.markdown("""
    <link rel="manifest" href="/static/manifest.json">
    <meta name="theme-color" content="#667eea">
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="default">
    <meta name="apple-mobile-web-app-title" content="Aarogya Sahayak AI">
    """, unsafe_allow_html=True)
    