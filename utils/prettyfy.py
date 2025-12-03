from IPython.display import HTML, display

def pretty_answer(text):
    display(HTML(f"""
    <div style="
        border-left: 4px solid #00e676;
        padding: 14px 18px;
        background: #1e1e1e;
        color: #e0e0e0;
        font-family: 'Segoe UI', sans-serif;
        font-size: 16px;
        line-height: 1.5;
        border-radius: 6px;
        box-shadow: 0 0 10px rgba(0,0,0,0.3);
        white-space: pre-wrap;
    ">
        {text}
    </div>
    """))


