"""Streamlit integration check; run from this directory with python test_app.py."""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file('app.py', default_timeout=180).run()
assert not at.exception, at.exception
at.selectbox[0].select('JD01: Software Developer').run()
assert not at.exception
rank = lambda: [b for b in at.button if b.label == 'Rank candidates'][0]
rank().click().run()
assert not at.exception, at.exception
assert not at.error, at.error
df = at.dataframe[0].value
assert len(df) == 8 and 'software_developer' in df.iloc[0]['CV file']
print(df.to_string(index=False))
at.selectbox[0].select('JD04: Registered Nurse').run()
assert not at.exception
assert 'res' not in at.session_state
assert any('Inputs changed' in info.value for info in at.info)
rank().click().run()
assert not at.exception and not at.error, (at.exception, at.error)
df = at.dataframe[0].value
assert len(df) == 8 and 'registered_nurse' in df.iloc[0]['CV file']
print(df.to_string(index=False))
at.radio[0].set_value('kw_coverage').run()
assert not at.exception
assert 'registered_nurse' in at.dataframe[0].value.iloc[0]['CV file']
at.radio[0].set_value('sbert').run()
assert not at.exception
assert any('not computed' in w.value for w in at.warning)
print('Streamlit integration tests passed.')
