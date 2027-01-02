from pydantic import BaseModel, ConfigDict, Field


class ImportantDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person_customer: str
    seller: str
    manufacturer: str
    product_service: str
    purchase_date: str
    amount: str
    warranty: str
    reference_numbers: list[str]


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    description: str


class DocumentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_name: str
    document_summary: str
    important_details: ImportantDetails
    key_information: list[str]
    requested_resolution: str
    missing_or_unclear_information: list[str]
    source_limitations: list[str]
    source_references: list[SourceReference]
