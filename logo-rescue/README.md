# Logo Rescue

**English** · [Русский](#русская-версия)

A Claude skill that turns a logo screenshot into a clean SVG, PDF and transparent PNG (color, white, black) and gives you the HEX and RGB colors.

**Who it's for:** marketers who got a picture instead of the original logo.

**How it works**
1. Attach the picture and type "Clean up this logo".
2. The skill checks the source. If it isn't good enough, it says so and explains how to get a better one.
3. If it is, you get a PNG preview.
4. Say which files you want, for example "SVG and a white PNG". Each file arrives separately.

**Installation:** [guide (PDF)](docs/install-en.pdf)

**Minimum source:** capital letters at least 35 px tall, a logo with a name at least 400 px wide, a solid background, and the whole logo visible and sharp. Screenshots and files only: photos of screens or signs and logos shot at an angle won't work. Details: [logo requirements (PDF)](docs/logo-requirements-en.pdf).

**Without Claude:**

    pip install -r requirements.txt
    python3 scripts/logo_rescue.py logo.png -o out/brand -n brand
    python3 scripts/logo_rescue.py logo.png -o out/brand -n brand --export svg,png --versions color,white

**Limits:** solid colors and linear gradients. Radial gradients, 3D effects and highlights are not supported. It can't identify Pantone colors. The result is a reconstruction, so get the logo owner's approval before printing. Logos belong to their owners.

---

<a id="русская-версия"></a>

# Русская версия

Скилл для Claude: делает из скриншота логотипа чистые SVG, PDF и PNG с прозрачным фоном (цветной, белый, чёрный) и называет цвета HEX/RGB.

**Кому:** маркетологам, которым вместо исходника прислали картинку.

**Как работает**
1. Прикрепите картинку: «Приведи этот логотип в порядок».
2. Скилл оценит исходник. Если он не годится, честно скажет об этом и объяснит, как добыть хороший.
3. Если годится, покажет превью в PNG.
4. Скажите, что вывести, например: «SVG и белый PNG». Файлы придут по отдельности.

**Установка:** [инструкция (PDF)](docs/install-ru.pdf)

**Минимальный исходник:** заглавные буквы от 35 px, логотип с названием от 400 px шириной, ровный фон, логотип виден целиком и чётко. Только скриншот или файл: фото экрана, вывески и логотип под углом не подходят. Подробно: [требования к логотипу (PDF)](docs/logo-requirements-ru.pdf).

**Без Claude:**

    pip install -r requirements.txt
    python3 scripts/logo_rescue.py logo.png -o out/brand -n brand
    python3 scripts/logo_rescue.py logo.png -o out/brand -n brand --export svg,png --versions color,white

**Ограничения:** ровные цвета и прямые градиенты. Круговые градиенты, объём и блики не поддерживаются. Pantone не определяется. Результат является реконструкцией: перед печатью согласуйте его с владельцем логотипа. Права на логотипы принадлежат их владельцам.
