import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

# load clean dataset
file_path = "data/processed/telco_churn_clean.csv"
df= pd.read_csv(file_path)

# basic dataset information
print("dataset shape:", df.shape)
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print((df["Churn"].value_counts(normalize = True)*100).round(2))

# churn rate by contract type
contract_churn = (df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean()*100).round(2))

print("\nChurn rate by contract (%):")
print(contract_churn)

# churn rate by internet service
internet_churn = (df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean()*100).round(2))

print("\nChurn rate by internet service(%):")
print(internet_churn)

# save contract churn chart
plt.figure(figsize=(8,5))
sns.barplot(x=contract_churn.index, y= contract_churn.values)
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.tight_layout()
plt.savefig("data/processed/churn_by_contract.png", dpi = 150)
plt.show()

# churn rate by payment method
payment_churn = (df.groupby("PaymentMethod")
                 ["Churn"].apply(lambda x: (x == "Yes").mean()*100).round(2).sort_values(ascending=False))

print("\nChurn rate by payment method(%):")
print(payment_churn)

# churn rate by paperless billing 
billing_churn = (df.groupby("PaperlessBilling")["Churn"].apply(lambda x: (x == "Yes").mean()*100).round(2))

print("\nChurn rate by paperless billing(%):")
print(billing_churn)

#plot payment method churn rates
plt.figure(figsize=(10, 5))
sns.barplot(x=payment_churn.index, y= payment_churn.values)
plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("data/processed/churn_by_payment_method.png",dpi=150)
plt.show()