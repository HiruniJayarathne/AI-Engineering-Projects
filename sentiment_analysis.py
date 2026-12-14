import dotenv
from transformers import pipeline
import os
from openai import OpenAI

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.classifier= pipeline('zero-shot-classification','typeform/distilbert-base-uncased-mnli')

        self.messages =[
            {
                'role': 'system',
                'content': '''Classify the sentiment of the text as positive,negative , or neutral'''
            },
            {
                'role': 'user',
                'content': 'I absolutely loved this resturant!'
            },
            {
                'role': 'assistant',
                'content': 'positive'
            },
            {
                'role': 'user',
                'content': 'The wait time was way too long'
            },
            {
                'role': 'assistant',
                'content': 'negative'
            },
            {
                'role': 'user',
                'content': 'It was an average experience,nothing special'
            },
            {
                'role': 'assistant',
                'content': 'neutral'
            }
    ]

    def sentiment_analysis(self,text):
        #labels =['positive','negative','neutral']
        labels =['finance','health','sport']
        result = self.classifier(text,candidate_labels=labels)
        return result

def main():
    analyzer = Analyzer()
    sentiment=analyzer.sentiment_analysis('Fitness activity is good for our body')
    print(sentiment)

if __name__ == '__main__':
    main()

