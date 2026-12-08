"""Имитация инструментов календаря, списка покупок и задач. Состояние хранится в памяти процесса."""

from dataclasses import dataclass, field

from swa.extraction.schemas import CalendarEvent, Extraction, ShoppingList, Task


@dataclass
class Workspace:
    events: list[CalendarEvent] = field(default_factory=list)
    shopping: list[dict] = field(default_factory=list)
    tasks: list[Task] = field(default_factory=list)

    def execute(self, action: Extraction) -> str:
        """Запускает инструмент, соответствующий проверенному извлечению, и описывает результат."""
        match action:
            case CalendarEvent():
                self.events.append(action)
                where = f" at {action.location}" if action.location else ""
                return (f"Created event '{action.title}' on {action.date} "
                        f"{action.start_time:%H:%M}{where}.")
            case ShoppingList():
                self.shopping.extend(item.model_dump() for item in action.items)
                return "Added to shopping list: " + ", ".join(i.name for i in action.items) + "."
            case Task():
                self.tasks.append(action)
                due = f" due {action.due_date}" if action.due_date else ""
                return f"Created task '{action.title}'{due}."
            case _:
                return "I found nothing to add to your calendar, tasks or shopping list."
