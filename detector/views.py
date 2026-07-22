from django.shortcuts import render
from django.http import HttpResponse

from .utils import model, vectorizer


def home(request):
    return HttpResponse("Fake News Detection System")


def home(request):
    return render(request, "index.html")
from django.shortcuts import render
from .utils import model, vectorizer, clean_text

def home(request):

    prediction = None
    confidence = None

    if request.method == "POST":

        news = request.POST.get("news")

        cleaned_news = clean_text(news)

        news_vector = vectorizer.transform([cleaned_news])

        result = model.predict(news_vector)[0]

        probability = model.predict_proba(news_vector)

        confidence = round(max(probability[0]) * 100, 2)

        if result == 1:
            prediction = "REAL"
        else:
            prediction = "FAKE"

    return render(request, "index.html", {
        "prediction": prediction,
        "confidence": confidence,
    })
from django.shortcuts import render
from .utils import model, vectorizer, clean_text
from .models import Prediction


def home(request):

    prediction = None
    confidence = None

    if request.method == "POST":

        news = request.POST.get("news")

        cleaned_news = clean_text(news)

        vector = vectorizer.transform([cleaned_news])

        result = model.predict(vector)[0]

        probability = model.predict_proba(vector)

        confidence = round(max(probability[0]) * 100, 2)

        prediction = "REAL" if result == 1 else "FAKE"

        Prediction.objects.create(
            news=news,
            prediction=prediction,
            confidence=confidence
        )

    history = Prediction.objects.order_by("-created_at")[:10]

    return render(request, "index.html", {
        "prediction": prediction,
        "confidence": confidence,
        "history": history
    })