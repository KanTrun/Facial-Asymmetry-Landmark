import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:facial_asymmetry_mobile/main.dart' as app;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('Full app flow test', (WidgetTester tester) async {
    // 1. Start App
    app.main();
    await tester.pumpAndSettle();

    // 2. Camera Permission (Mocked or assumes granted in test environment)
    // In real integration tests on device, we might need to handle permission dialogs
    // or grant them via adb before running tests.

    // Check if CameraScreen is displayed
    expect(find.text('START ASSESSMENT'), findsOneWidget);
    expect(find.text('RESET'), findsOneWidget);

    // 3. Start Assessment
    await tester.tap(find.text('START ASSESSMENT'));
    await tester.pump();

    // 4. Verify UI updates (Metrics panel visible)
    expect(find.byIcon(Icons.analytics), findsOneWidget);

    // Wait for some frames (simulating usage)
    await Future.delayed(const Duration(seconds: 5));
    await tester.pumpAndSettle();

    // Since we can't easily simulate a face and completing the protocol without a real camera feed
    // responding with specific landmarks in this basic test, we verify the controls are responsive.

    // 5. Reset
    await tester.tap(find.text('RESET'));
    await tester.pump();
  });
}
