# Deep-Research-Assistant-with-CrewAI
Research any topic with specialized agents to research, summarize and present information in PDF format using CrewAI and LangChain.

## Demo

A ready-made example lives in [`demo/`](demo/): a corporate-style query,
*"What are the main benefits and risks of using generative AI for enterprise customer support?"*
(breadth 2, depth 1), run through the Researcher → Summarizer → Presenter crew.

- Sample output: [`demo/sample_report.md`](demo/sample_report.md) and [`demo/sample_report.pdf`](demo/sample_report.pdf)

To reproduce it:

```bash
ollama pull qwen2.5:7b            # local open-weight model
echo "FIRECRAWL_KEY=your_key" > .env   # optional; falls back to the local LLM if missing/invalid
pip install crewai langchain-ollama streamlit reportlab python-dotenv requests   # Python 3.10-3.13
python demo/run_demo.py           # headless run
streamlit run main.py             # or use the UI with the same query
```
