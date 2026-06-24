import cv2
from pathlib import Path


def ask_image():
    while True:
        image_path = input("Vnesi pateka do slikata: ").strip().strip('"').strip("'")

        if image_path == "":
            print("Greska: Ne vnese pateka. Probaj pak.\n")
            continue

        image_path = Path(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            print("Greska: Slikata ne moze da se otvori.")
            print("Proveri dali patekata e tocna i probaj pak.\n")
            continue

        return image_path, image


def ask_blur():
    while True:
        value = input("Vnesi blur od 1 do 100: ").strip()

        try:
            blur_level = int(value)
        except ValueError:
            print("Greska: Mora da vneses cel broj, primer 10, 20 ili 50.\n")
            continue

        if blur_level < 1 or blur_level > 100:
            print("Greska: Blur mora da bide od 1 do 100.\n")
            continue

        return blur_level


def main():
    print("Zamagluvanje i anonimizacija na lica\n")

    # Nema da prodolzi dodeka ne vnese validna slika
    image_path, image = ask_image()

    # Nema da prodolzi dodeka ne vnese validen blur
    blur_level = ask_blur()

    # Pretvaranje vo siva slika
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Vcituvanje na Haar Cascade model
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        print("Greska: Haar Cascade ne moze da se vcita.")
        return

    # Detekcija na lica
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=10
    )

    if len(faces) == 0:
        print("Ne e pronajdeno lice.")
        print("Probaj so pojasna slika kade liceto e svrteno napred.")
        return

    print(f"\nPronajdeni lica: {len(faces)}")

    sigma = blur_level / 7


    result = image.copy()
    detected = image.copy()

    for (x, y, w, h) in faces:
        # Zelen pravoagolnik za prikaz na detekcijata
        cv2.rectangle(
            detected,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Go zemame samo delot kade shto e liceto
        face_roi = result[y:y + h, x:x + w]

        blurred_face = cv2.GaussianBlur(
            face_roi,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

        # Go vrakjame zamaglenoto lice na istoto mesto
        result[y:y + h, x:x + w] = blurred_face

    # Zacuvuvanje vo results folder
    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    output_path = results_folder / f"blurred_{image_path.name}"

    saved = cv2.imwrite(str(output_path), result)

    if not saved:
        print("Greska: Rezultatnata slika ne moze da se zacuva.")
        return

    print(f"Zacuvana slika: {output_path}")

    # Prozori za prikaz
    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Detected Faces", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Blurred Faces", cv2.WINDOW_NORMAL)

    cv2.imshow("Original", image)
    cv2.imshow("Detected Faces", detected)
    cv2.imshow("Blurred Faces", result)

    print("Pritisni bilo koe kopce vo prozorecot za da zatvoris.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()