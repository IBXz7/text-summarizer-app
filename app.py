from transformers import pipeline
import gradio as gr

#    Downloding the summarizing model from Hugging Face
#    This is a lightwgeth model for more powerful model use "facebook/bart-large-cnn"
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

#   Calling the summarizing function 
#   The output can be fixed by chnging the varebales max_lenght & min_length 
def summarize_text(text):
    result = summarizer(text, max_length=130, min_length=30, do_sample=False)
    return result[0]["summary_text"]

#   User interface
interface = gr.Interface(
    fn=summarize_text,
    inputs=gr.Textbox(lines=10, placeholder="Write the text here ..."),
    outputs="text",
    title="AI Text Summarizer",
    description="Text Summarizing using Hugging Face"
)

interface.launch()