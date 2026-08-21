#bar graph
import matplotlib.pyplot as plt
student=["x","y","z"]
marks=[10,20,30]
bars=plt.bar(student,marks,color=['blue','red','green','yellow'])
plt.title("Student marks")
plt.xlabel("student")
plt.ylabel("marks")
plt.show()