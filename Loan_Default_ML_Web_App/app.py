
from flask import Flask, render_template, request
import joblib, pandas as pd

app=Flask(__name__)
model=joblib.load("model/loan_model.pkl")

@app.route("/", methods=["GET","POST"])
def index():
    result=None
    if request.method=="POST":
        try:
            data=request.form.to_dict()
            for k in ["Age","Income","Loan_Amount","Interest_Rate"]:
                if k in data: data[k]=float(data[k])
            df=pd.DataFrame([data])
            pred=model.predict(df)[0]
            prob=model.predict_proba(df)[0][1]
            result={
                "risk":"HIGH RISK" if pred==1 else "LOW RISK",
                "confidence":round(prob*100,2)
            }
        except Exception as e:
            result={"risk":"Error: "+str(e),"confidence":0}
    return render_template("index.html",result=result)

if __name__=="__main__":
    app.run(debug=True)
