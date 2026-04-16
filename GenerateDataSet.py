import pandas as pd
import numpy as np

file_path = "student_performance_custom.xlsx"
df = pd.read_excel(file_path)

def generate_students(df, n_new=500):
    new_rows = []

    for i in range(n_new):
        student_id = int(df['StudentID'].max()) + i + 1
        name = f"Student{student_id}"
        age = np.random.randint(18, 23)
        gender = np.random.choice(['M', 'F'])

        attendance = int(np.clip(np.random.normal(80, 10), 50, 100))
        cgpa = round(np.clip(np.random.normal(7, 1), 5, 10), 1)
        study_hours = round(np.clip(np.random.normal(3, 1), 1, 6), 1)
        iats = int(np.clip(np.random.normal(60, 10), 40, 90))

        prob_pass = (attendance/100 + cgpa/10 + study_hours/6 + iats/100) / 4
        result = 'Pass' if np.random.rand() < prob_pass else 'Fail'

        new_rows.append([
            student_id, name, age, gender,
            attendance, cgpa, study_hours, iats, result
        ])

    return pd.DataFrame(new_rows, columns=df.columns)

df_new = generate_students(df, 500)

df_augmented = pd.concat([df, df_new], ignore_index=True)
df_augmented = df_augmented.sample(frac=1).reset_index(drop=True)

df_augmented.to_excel(file_path, index=False)

print("✅ Dataset updated with FULL columns!")