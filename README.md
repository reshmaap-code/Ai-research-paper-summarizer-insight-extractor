# AI Research Paper Summarizer and Insight Extractor

## Overview

This project is an AI-powered system that performs semantic search, summarization, and insight extraction from research papers using a Retrieval-Augmented Generation (RAG) approach.

## Problem Statement

Understanding research papers is time-consuming. This project simplifies literature review by enabling semantic search and automatic extraction of key insights.

## Features

* Semantic search using FAISS
* Research paper summarization
* Insight extraction (methods, datasets, key findings)
* Integration with ArXiv and PubMed
* Multi-LLM support with fallback (Groq and Gemini)
* Graph visualization using Neo4j

## Tech Stack

* Python
* Streamlit
* FAISS (vector database)
* Neo4j (graph database)
* HuggingFace embeddings
* Groq API
* Gemini API

## How It Works

1. Collect research papers from APIs or PDFs
2. Extract and clean text
3. Convert text into embeddings and store in FAISS
4. Perform semantic search based on user query
5. Generate summaries and extract insights using language models

## Run Locally

```bash
pip install -r requirements.txt
streamlit run main.py
