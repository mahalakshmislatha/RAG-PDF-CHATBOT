
from pypdf import PdfReader

def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            text += f"\n--- Page {page_number} ---\n"
            text += page_text

    return text


if __name__ == "__main__":

    extracted_text = extract_text("sample.pdf")

    print("PDF TEXT EXTRACTION SUCCESSFUL!")

    print(extracted_text)
