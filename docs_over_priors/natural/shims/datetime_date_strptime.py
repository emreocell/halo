"""Python 3.14: `datetime.date.strptime`.

`datetime.datetime.strptime` hands the parsed fields to its class as constructor arguments, so a subclass that
keeps them gives `date` the fields without the validation of the time of day. The C type cannot be patched, so it is
replaced on the facade by a subclass whose metaclass still recognises the released instances (`datetime.datetime`
stays a subclass of the released `date`).
"""

import datetime


class _Fields(datetime.datetime):
    def __new__(cls, *fields):
        return fields


class _Released(type):
    def __instancecheck__(cls, instance):
        released = cls.__dict__.get("_released")
        return type.__instancecheck__(cls, instance) if released is None else isinstance(instance, released)

    def __subclasscheck__(cls, subclass):
        released = cls.__dict__.get("_released")
        return type.__subclasscheck__(cls, subclass) if released is None else issubclass(subclass, released)


class date(datetime.date, metaclass=_Released):
    _released = datetime.date

    @classmethod
    def strptime(cls, date_string, format, /):
        return cls(*_Fields.strptime(date_string, format)[:3])


_FACADE_PATCHES = {"datetime": ({"date": date}, ())}
