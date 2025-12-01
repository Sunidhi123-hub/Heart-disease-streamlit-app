import ollama

# Replace with your actual installed model name in Ollama
model_name = "llama3.2:1b"

# Function to send chat messages to Ollama model
def chat_with_ollama(messages):
    response = ollama.chat(model=model_name, messages=messages)
    return response.message.content

def main():
    print("Enter the markdown text of your medical report:")
    markdown_text = input()

    # Summarization prompt
    messages = [
        {"role": "user", "content": f"Summarize the following medical report in markdown format:\n\n{markdown_text}"}
    ]

    summary = chat_with_ollama(messages)
    print("\nSummary:\n", summary)

    print("\nYou can now ask follow-up questions. Type 'exit' to quit.")
    chat_history = messages + [{"role": "assistant", "content": summary}]

    while True:
        user_question = input("\nYour question: ")
        if user_question.lower() == "exit":
            break
        chat_history.append({"role": "user", "content": user_question})
        answer = chat_with_ollama(chat_history)
        print("\nAssistant:", answer)
        chat_history.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    main()
