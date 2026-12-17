{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

{% if "model_fields" in members %}
.. autopydantic_model:: {{ objname }}
   :inherited-members: BaseModel
{% else %}
.. autoclass:: {{ objname }}
   :show-inheritance:
{% endif %}
