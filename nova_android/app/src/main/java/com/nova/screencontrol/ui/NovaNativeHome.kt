package com.nova.screencontrol.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun NovaNativeHome() {
    var selectedTab by remember { mutableIntStateOf(0) }
    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            NavigationBar(
                containerColor = Color(0xFF081222),
                contentColor = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.navigationBarsPadding()
            ) {
                val tabs = listOf("Chat", "Memory", "Tools", "Settings")
                val symbols = listOf("✦", "◈", "⌘", "⚙")
                tabs.forEachIndexed { index, label ->
                    NavigationBarItem(
                        selected = selectedTab == index,
                        onClick = { selectedTab = index },
                        icon = { Text(symbols[index], fontSize = 20.sp) },
                        label = { Text(label, fontSize = 11.sp) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = Color(0xFF75AEFF),
                            selectedTextColor = Color(0xFF9BC4FF),
                            indicatorColor = Color(0xFF172D4B),
                            unselectedIconColor = Color(0xFF71839F),
                            unselectedTextColor = Color(0xFF71839F)
                        )
                    )
                }
            }
        }
    ) { insets ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(insets)
                .background(
                    Brush.verticalGradient(
                        listOf(Color(0xFF071326), Color(0xFF040914), Color(0xFF030711))
                    )
                )
                .padding(horizontal = 20.dp, vertical = 18.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = Color(0xFF10294A),
                    modifier = Modifier.size(44.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text("N", color = Color(0xFF9CC7FF), fontSize = 24.sp, fontWeight = FontWeight.Bold)
                    }
                }
                Spacer(Modifier.width(12.dp))
                Column {
                    Text("NOVA", color = MaterialTheme.colorScheme.onBackground, fontSize = 21.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 2.sp)
                    Text("PERSONAL AI", color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 10.sp, letterSpacing = 2.sp)
                }
                Spacer(Modifier.weight(1f))
                Surface(color = Color(0xFF102238), shape = CircleShape) {
                    Text("ONLINE", color = Color(0xFF79D6B0), fontSize = 10.sp, fontWeight = FontWeight.Medium, modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp))
                }
            }

            Spacer(Modifier.height(34.dp))
            Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                Box(
                    modifier = Modifier
                        .size(174.dp)
                        .shadow(32.dp, CircleShape)
                        .background(
                            Brush.radialGradient(
                                listOf(Color(0xFF2869C8), Color(0xFF102B55), Color(0x00050B16))
                            ),
                            CircleShape
                        ),
                    contentAlignment = Alignment.Center
                ) {
                    Box(
                        Modifier
                            .size(108.dp)
                            .background(
                                Brush.radialGradient(listOf(Color(0xFF5FA5FF), Color(0xFF123D78), Color(0xFF071326))),
                                CircleShape
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        Text("N", color = Color(0xFFEAF4FF), fontSize = 46.sp, fontWeight = FontWeight.Light)
                    }
                }
            }

            Spacer(Modifier.height(26.dp))
            Text(
                when (selectedTab) {
                    0 -> "Your space, Master."
                    1 -> "Your memories"
                    2 -> "NOVA tools"
                    else -> "Settings"
                },
                color = MaterialTheme.colorScheme.onBackground,
                fontSize = 25.sp,
                fontWeight = FontWeight.SemiBold
            )
            Spacer(Modifier.height(8.dp))
            Text(
                when (selectedTab) {
                    0 -> "The native NOVA interface is taking shape."
                    1 -> "Memory integration will connect to your existing NOVA account."
                    2 -> "Native phone capabilities will live here."
                    else -> "Your NOVA preferences will live here."
                },
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                fontSize = 14.sp,
                lineHeight = 21.sp
            )
            Spacer(Modifier.height(22.dp))
            Surface(
                modifier = Modifier.fillMaxWidth(),
                color = Color(0xCC0C1A2D),
                shape = RoundedCornerShape(22.dp),
                border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF1A3558))
            ) {
                Column(Modifier.padding(18.dp)) {
                    Text("NATIVE FOUNDATION", color = Color(0xFF8ABEFF), fontSize = 10.sp, letterSpacing = 1.8.sp, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.height(9.dp))
                    Text("This is the new Android UI shell.", color = MaterialTheme.colorScheme.onSurface, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                    Spacer(Modifier.height(5.dp))
                    Text("Chat, login, voice and memory will be connected in stages. Your existing NOVA app remains the working version during migration.", color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 13.sp, lineHeight = 19.sp)
                }
            }
            Spacer(Modifier.weight(1f))
            Text(
                "NOVA • NATIVE ANDROID",
                color = Color(0xFF536985),
                fontSize = 10.sp,
                letterSpacing = 1.5.sp,
                modifier = Modifier.align(Alignment.CenterHorizontally)
            )
        }
    }
}
