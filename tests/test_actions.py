import unittest
from unittest.mock import Mock, patch
from backend.action_engine.action_executor import ActionExecutor
from backend.action_engine.action_router import ActionRouter
from backend.action_engine.tool_registry import registry, ToolDefinition, ToolParameter
from configs.settings import JarvisSettings


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.settings = JarvisSettings()
        self.db = Mock()
        self.handler = Mock(return_value={'message': 'fixture complete'})
        self.tools = {'fixture': ToolDefinition('fixture', 'test only', [ToolParameter('title','string','title')], self.handler)}
        self.patch = patch.object(registry, '_tools', self.tools)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.executor = ActionExecutor(self.db, Mock(), self.settings)
        self.router = ActionRouter(self.executor, self.settings)

    def execute(self, **overrides):
        values = dict(intent='fixture', parameters={'title':'fixture'}, confidence=1)
        values.update(overrides)
        return self.executor.execute(**values)

    def test_low_risk_high_confidence_executes(self):
        self.assertEqual(self.execute()['status'], 'success')
        self.handler.assert_called_once()

    def test_disabled_engine_blocks_router_and_direct_executor(self):
        self.settings.action_engine.enabled = False
        self.assertEqual(self.execute()['status'], 'error')
        self.assertEqual(self.router.route({'intent':'fixture','parameters':{'title':'fixture'},'confidence':1},'fixture')[0], 'error')
        self.handler.assert_not_called()

    def test_safe_mode_blocks_high_risk_even_if_confirmed(self):
        self.tools['fixture'].risk_level = 'high'
        self.assertEqual(self.execute(confirmed=True)['status'], 'error')
        self.handler.assert_not_called()

    def test_risky_action_requires_confirmation_at_execution(self):
        for risk in ['medium','high']:
            self.tools['fixture'].risk_level = risk
            self.settings.system.safe_mode = False
            self.assertEqual(self.execute()['status'], 'error')
            self.assertEqual(self.execute(confirmed=True)['status'], 'success')

    def test_missing_and_low_confidence_do_not_auto_execute(self):
        for confidence in [None,0,0.3]:
            self.assertEqual(self.execute(confidence=confidence)['status'], 'error')
        self.handler.assert_not_called()
        self.assertEqual(self.router.route({'intent':'fixture','parameters':{'title':'fixture'}},'fixture')[0], 'pending_clarification')

    def test_malformed_confidence_never_executes(self):
        for confidence in [float('nan'),float('inf'),-1,2,'1',True,10**1000]:
            self.assertEqual(self.execute(confidence=confidence,confirmed=True)['status'], 'error')
            self.assertEqual(self.router.route({'intent':'fixture','confidence':confidence},'fixture')[0], 'error')
        self.handler.assert_not_called()

    def test_parameter_schema_blocks_missing_wrong_and_unknown_values(self):
        for parameters in [{},{'title':''},{'title':False},[],{'title':'x','unexpected':1}]:
            self.assertEqual(self.execute(parameters=parameters)['status'], 'error')
        self.handler.assert_not_called()

    def test_numeric_enum_and_boolean_rules(self):
        self.tools['fixture'].parameters = [ToolParameter('count','number','count'),ToolParameter('state','string','state',enum=['ready']),ToolParameter('enabled','boolean','enabled')]
        valid={'count':2,'state':'ready','enabled':True}
        self.assertEqual(self.execute(parameters=valid)['status'], 'success')
        for field,value in [('count',True),('count',float('nan')),('count',10**1000),('state','other'),('enabled',1)]:
            self.assertEqual(self.execute(parameters={**valid,field:value})['status'], 'error')

    def test_handler_cannot_mutate_caller_or_audit_parameters(self):
        self.handler.side_effect = lambda parameters: parameters.pop('title')
        parameters={'title':'fixture'}
        self.assertEqual(self.execute(parameters=parameters)['status'], 'success')
        self.assertEqual(parameters,{'title':'fixture'})
        self.assertEqual(self.db.log_action.call_args.kwargs['parameters'],parameters)

    def test_failed_execution_is_not_reported_as_executed(self):
        self.handler.side_effect = RuntimeError('fixture failure')
        self.assertEqual(self.router.route({'intent':'fixture','parameters':{'title':'fixture'},'confidence':1},'fixture')[0], 'error')
        self.assertEqual(self.db.log_action.call_args.kwargs['result_status'],'error')

    def test_invalid_action_names_and_risk_do_not_execute(self):
        self.assertEqual(self.execute(intent=[])['status'],'error')
        self.tools['fixture'].risk_level='unknown'
        self.assertEqual(self.execute()['status'],'error')
        self.handler.assert_not_called()
