import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Chargement du dataset
df = pd.read_csv("tested.csv")

# Suppression des colonnes inutiles
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin','Fare'])

# Remplacement des valeurs manquantes
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Encodage des variables catégorielles
df['Sex'] = df['Sex'].replace({
    'male': 0,
    'female': 1
})

df['Embarked'] = df['Embarked'].replace({
    'Q': 0,
    'S': 1,
    'C': 2
})
# Vérification des valeurs manquantes restantes
print("Valeurs manquantes restantes :")
print(df.isnull().sum())

# Variables explicatives et variable cible
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Embarked']]
y = df['Survived']

# Séparation des données
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Création et entraînement du modèle
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# Évaluation
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nPourcentage de prédictions correctes : {:.2f}%".format(accuracy * 100))

print("\nMatrice de confusion :")
print(cm)