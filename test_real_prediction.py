from src.predict import predict_score

result = predict_score(
    studytime=2,
    failures=0,
    absences=4,
    g1=12,
    g2=13
)

print("Random Forest Prediction:", result, "/ 20")